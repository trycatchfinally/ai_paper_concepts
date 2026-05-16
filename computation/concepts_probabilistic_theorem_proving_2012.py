"""
Gogate & Domingos (2012) — "Probabilistic Theorem Proving"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field

# ── §2: Logic and Theorem Proving — Propositional Layer ───────────────────────

# paper: "atoms — individual symbols representing propositions" (§2)
Atom = str

@dataclass(frozen=True)
class Literal:
    """A literal is an atom or its negation (§2)."""
    atom:    Atom
    negated: bool = False

    def __neg__(self) -> Literal:
        return Literal(atom=self.atom, negated=not self.negated)

    def __str__(self) -> str:
        return f"¬{self.atom}" if self.negated else self.atom

# paper: "clause — a disjunction of literals" (§2)
Clause = frozenset[Literal]

# paper: "CNF formula — a conjunction of clauses" (§2)
CNF = list[Clause]

# paper: "world — an assignment of truth values to all atoms" (§2)
World = dict[Atom, bool]

def is_model(world: World, cnf: CNF) -> bool:
    """A world is a model of a CNF iff every clause is satisfied (§2)."""
    for clause in cnf:
        if not any(
            (not lit.negated and world.get(lit.atom, False)) or
            (lit.negated and not world.get(lit.atom, True))
            for lit in clause
        ):
            return False
    return True

# ── §2: Theorem Proving (Algorithm 1) ─────────────────────────────────────────

def cnf_of(kb_plus_neg_query: CNF) -> CNF:
    """Stub: convert arbitrary formulas to CNF (§2)."""
    # Real Tseitin transformation omitted; CNF conversion is not the paper's contribution.
    return kb_plus_neg_query

def sat(cnf: CNF) -> bool:
    """
    Stub: SAT solver — returns True if CNF is satisfiable (§2, Algorithm 1).
    paper: "Algorithm 1: TP(KB K, query Q) — return ¬SAT(CNF(K ∪ {¬Q}))" (§2).
    Full DPLL implementation omitted; SAT solving is background, not the contribution.
    """
    return False   # stub

def theorem_prove(kb: CNF, query: Clause) -> bool:
    """
    Standard theorem proving by refutation (Algorithm 1, §2).
    paper: "K entails Q iff KQ = K ∪ {¬Q} is unsatisfiable" (§2).
    """
    k_q = list(kb) + [frozenset({-lit for lit in query})]  # add ¬Q
    return not sat(cnf_of(k_q))

# ── §2: DPLL — Splitting Algorithm ────────────────────────────────────────────

def unit_propagate(cnf: CNF, assignment: dict[Atom, bool]) -> tuple[CNF, dict[Atom, bool]]:
    """
    Unit propagation: if a clause contains a single unassigned literal, assign it (§2).
    paper: "unit clause consists of a single literal" (§2).
    Stub — bookkeeping details omitted.
    """
    return cnf, assignment   # stub

def dpll(cnf: CNF, assignment: dict[Atom, bool] | None = None) -> bool:
    """
    DPLL algorithm (Davis-Putnam-Logemann-Loveland, §2).
    paper: "DPLL replaces elimination step with a splitting step:
    instead of eliminating all clauses containing A, resolve with A,
    simplify and recurse, then do the same with ¬A" (§2).
    paper: "DPLL has linear space complexity vs exponential for Davis-Putnam" (§2).
    """
    if assignment is None:
        assignment = {}
    return False   # stub — recursive splitting on chosen variable

# ── §3: Probabilistic Knowledge Base (PKB) ────────────────────────────────────

@dataclass
class PKB:
    """
    Probabilistic knowledge base — the paper's central representation (§3).
    paper: "a set of formulas and their probabilities together with the maximum entropy
    assumption" (§3).
    Equivalently: a log-linear model with formulas as features.
    """
    formulas:   list[Clause]   # Fi — the formula features
    potentials: list[float]    # φi — soft formulas have φi > 0; hard formulas have φi = 0

    def __post_init__(self) -> None:
        assert len(self.formulas) == len(self.potentials)

# paper: "world x — assignment of truth values to all atoms" (§3).
# We reuse the World = dict[Atom, bool] type alias defined above.
# paper: "P(X=x) = (1/Z) ∏_i φ_i^{n_i(x)}" where n_i(x) = number of false groundings (§3).

def formula_potential(pkb: PKB, world: World, i: int) -> float:
    """
    paper: "Φi(x) = 1 if Fi is true in x, Φi(x) = φi ≥ 0 if false" (§3).
    """
    clause  = pkb.formulas[i]
    phi_i   = pkb.potentials[i]
    is_true = any(
        (not lit.negated and world.get(lit.atom, False)) or
        (lit.negated     and not world.get(lit.atom, True))
        for lit in clause
    )
    return 1.0 if is_true else phi_i

def unnormalized_probability(pkb: PKB, world: World) -> float:
    """
    paper: unnormalized P(X=x) = ∏_i Φi(x) (§3, Equation 1).
    """
    prob = 1.0
    for i in range(len(pkb.formulas)):
        prob *= formula_potential(pkb, world, i)
    return prob

# ── §3: Probabilistic Theorem Proving (PTP) — Problem Definition ──────────────

@dataclass
class PTPInstance:
    """
    paper: "Probabilistic theorem proving (PTP):
    Input: PKB K and query formula Q
    Output: P(Q|K)" (§3).
    """
    pkb:   PKB
    query: Clause   # the query formula Q

# paper §3, Equation 2: P(Q|K) = Z(K ∪ {(Q,0)}) / Z(K)
# where Z is the partition function (sum of unnormalized probabilities over all worlds).

# ── §4: Weighted Model Counting (WMC) ─────────────────────────────────────────

# paper: "WMC — assign a weight to each literal; weight of a world = product of weights
# of literals true in it; WMC = sum of weights of worlds satisfying the CNF" (§4)
LiteralWeights = dict[Literal, float]

def wmc(cnf: CNF, weights: LiteralWeights, atoms: list[Atom]) -> float:
    """
    Weighted model counting by exhaustive enumeration (§4).
    For each world (truth assignment), compute weight and sum over satisfying worlds.
    paper: Algorithm 4 uses DPLL-style conditioning + caching (§4); this is the naive version.
    """
    total = 0.0
    n = len(atoms)
    for mask in range(1 << n):
        world: World = {atoms[i]: bool((mask >> i) & 1) for i in range(n)}
        if not is_model(world, cnf):
            continue
        weight = 1.0
        for lit, w in weights.items():
            atom_val = world.get(lit.atom, False)
            lit_true  = atom_val if not lit.negated else not atom_val
            if lit_true:
                weight *= w
        total += weight
    return total

# ── §4: WCNF — Converting PKB to Weighted CNF (Algorithm 2) ───────────────────

@dataclass
class WCNF:
    """
    Weighted CNF representation of a PKB (Algorithm 2, §4).
    paper: "replace each soft formula Fi by Fi ⟺ Ai (where Ai is a new atom);
    assign to every ¬Ai literal a weight of φi (the potential when Fi is false)" (§4).
    """
    cnf:     CNF
    weights: LiteralWeights

def pkb_to_wcnf(pkb: PKB) -> WCNF:
    """
    Algorithm 2: WCNF(PKB K) — reduce PKB to weighted CNF (§4).
    Creates auxiliary atoms Ai for each soft formula, with weights on ¬Ai literals.
    paper: Theorem 1 proves Z(K) = WMC(WCNF(K)) (§4).
    """
    new_clauses: CNF = []
    weights:     LiteralWeights = {}
    aux_counter  = 0

    for _i, (formula, phi) in enumerate(zip(pkb.formulas, pkb.potentials)):
        if phi > 0:
            # soft formula: create auxiliary atom A_i
            aux   = f"_A{aux_counter}"
            aux_counter += 1
            # add hard clause: Fi ⟺ Ai  (split into two implications)
            # simplified here as two clauses: (¬Fi ∨ Ai) and (Fi ∨ ¬Ai)
            neg_fi = frozenset({-lit for lit in formula})
            a_lit  = Literal(aux, negated=False)
            na_lit = Literal(aux, negated=True)
            new_clauses.append(neg_fi | frozenset({a_lit}))
            new_clauses.append(formula | frozenset({na_lit}))
            # assign weight φi to ¬Ai
            weights[na_lit] = phi
        else:
            # hard formula: keep as-is
            new_clauses.append(formula)

    return WCNF(cnf=new_clauses, weights=weights)

# ── §4: PTP via WMC (Algorithm 3) ─────────────────────────────────────────────

def ptp(pkb: PKB, query: Clause, atoms: list[Atom]) -> float:
    """
    Algorithm 3: PTP(PKB K, query Q) = WMC(WCNF(K ∪ {(Q,0)})) / WMC(WCNF(K)) (§4).
    paper: "reducing PTP to lifted weighted model counting" (Abstract, §4).
    """
    pkb_with_q = PKB(
        formulas=list(pkb.formulas) + [query],
        potentials=list(pkb.potentials) + [0.0],  # hard: φ = 0
    )
    wcnf_kq = pkb_to_wcnf(pkb_with_q)
    wcnf_k  = pkb_to_wcnf(pkb)
    z_kq    = wmc(wcnf_kq.cnf, wcnf_kq.weights, atoms)
    z_k     = wmc(wcnf_k.cnf,  wcnf_k.weights,  atoms)
    return z_kq / z_k if z_k > 0 else 0.0

# ── §5: First-Order Lifting (LWMC) ────────────────────────────────────────────

@dataclass
class FOAtom:
    """
    A first-order atom: predicate + argument list of variables and/or constants (§2, §5).
    paper: "Friends(Anna, x) is an atom" (§2).
    """
    predicate: str
    args:      tuple[str, ...]   # variables (lowercase) or constants (uppercase convention)

@dataclass
class Substitution:
    """
    A substitution σ mapping variables to constants (§5).
    paper: "two first-order clauses can be resolved if they contain complementary literals
    that unify, i.e., there is a substitution making the two literals identical" (§2).
    """
    mapping: dict[str, str] = field(default_factory=dict)   # var → constant

def ground_fo_atom(atom: FOAtom, subst: Substitution) -> FOAtom:
    """Replace variables in atom using substitution → ground atom (§5)."""
    new_args = tuple(subst.mapping.get(a, a) for a in atom.args)
    return FOAtom(predicate=atom.predicate, args=new_args)

@dataclass
class LiftedClause:
    """
    A first-order clause with universally quantified variables (§5).
    paper: "LWMC — lifted weighted model counting, performed over first-order clauses
    with a set of substitutions S" (§5, Algorithm 5).
    """
    literals:  list[tuple[FOAtom, bool]]   # (atom, negated)
    variables: set[str]

# paper §5: LWMC — Algorithm 5 — recursively partitions groundings using lifted resolution.
# LWMC lifts WMC by:
#   1. Finding independent components (split by variable scope).
#   2. Applying lifted unit propagation when a unit lifted clause exists.
#   3. Splitting on a grounding of a chosen predicate.
# Stub — full lifted inference is the paper's main algorithmic contribution; too complex
# for a complete implementation here.

def lwmc_stub(
    cnf:     list[LiftedClause],
    substs:  list[Substitution],
    weights: LiteralWeights,
) -> float:
    """
    Stub for Algorithm 5: LWMC(CNF C, substitutions S, weights W) (§5).
    paper: "LWMC can be exponentially more efficient than first-order variable elimination;
    it is never less efficient (up to constants)" (§5).
    """
    return 0.0   # stub

# ── §6: Inference Hierarchy (Figure 1) ────────────────────────────────────────

# paper Figure 1 shows a hierarchy of problems connected by reductions:
#   TP0 (propositional TP) → SAT → MC → WMC → PTP
#   TP1 (first-order TP)   → LSAT → LMC → LWMC → PTP (lifted)
#
# Hard knowledge base (all φi = 0 or 1):   PKB → standard logical KB
# Graphical models (Bayesian nets, MRFs):   easily converted to PKB (§3)

INFERENCE_HIERARCHY: dict[str, str] = {
    "SAT":   "satisfiability (TP0 base)",
    "MC":    "model counting",
    "WMC":   "weighted model counting",
    "PTP":   "probabilistic theorem proving = LWMC (this paper)",
    "LWMC":  "lifted weighted model counting",
    "MPE":   "most probable explanation = weighted SAT",
}

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_literal_complement() -> None:
    # illustrates §2: ¬(¬A) = A
    a  = Literal("Rain", negated=False)
    na = -a
    assert na.negated is True
    assert (-na).negated is False

def test_example_unnormalized_probability() -> None:
    # illustrates §3 Equation 1: soft formula contributes φ when false
    kb = PKB(
        formulas=[frozenset({Literal("P")})],   # formula: P
        potentials=[0.5],                        # soft: φ = 0.5 when false
    )
    world_true:  World = {"P": True}
    world_false: World = {"P": False}
    assert formula_potential(kb, world_true,  0) == 1.0
    assert formula_potential(kb, world_false, 0) == 0.5

def test_example_wcnf_conversion() -> None:
    # illustrates Algorithm 2: soft formula F gets auxiliary atom and weight
    kb   = PKB(formulas=[frozenset({Literal("A")})], potentials=[0.3])
    wcnf = pkb_to_wcnf(kb)
    # should have created auxiliary atom with ¬_A0 having weight 0.3
    aux_neg = Literal("_A0", negated=True)
    assert aux_neg in wcnf.weights
    assert wcnf.weights[aux_neg] == 0.3

def test_example_wmc_trivial() -> None:
    # illustrates §4: WMC over {P} with no constraints = sum of all world weights
    # no clauses → all worlds satisfy; only weights matter
    atoms:   list[Atom] = ["P"]
    weights: LiteralWeights = {Literal("P", negated=False): 0.7,
                                Literal("P", negated=True):  0.3}
    result = wmc([], weights, atoms)
    # world {P=True}: weight = 0.7; world {P=False}: weight = 0.3; total = 1.0
    assert abs(result - 1.0) < 1e-9

def test_example_inference_hierarchy() -> None:
    # illustrates Fig. 1: PTP subsumes both TP (SAT) and PI (WMC)
    assert "PTP"  in INFERENCE_HIERARCHY
    assert "LWMC" in INFERENCE_HIERARCHY
    assert "SAT"  in INFERENCE_HIERARCHY

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full LWMC / Algorithm 5 implementation — recursive lifted splitting; primary contribution but prohibitively complex
# uncovered: lifted unit propagation (§5) — specialized simplification for lifted clauses; builds on LWMC
# uncovered: approximate PTP via sampling (§7) — MCMC-based; separate contribution, would need its own file
# uncovered: experiments (§8) — lifted VE and belief propagation comparisons; empirical, not code-amenable
# uncovered: maximum entropy / log-linear model training — background for PKB construction (§3), standard ML
# uncovered: Markov logic network encoding — mentioned in §3 as equivalent representation; well-known elsewhere
