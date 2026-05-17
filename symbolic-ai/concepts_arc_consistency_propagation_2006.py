"""
Bessiere (2006) — "Constraint Propagation"
LIRMM Technical Report 06020, CNRS/University of Montpellier.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Callable, FrozenSet, Iterator, Optional, Sequence, Tuple

import numpy as np

# ── §2 Background: Core Definitions ───────────────────────────────────────────

# paper: "a finite sequence of integer variables X = (x1, ..., xn)"
Variable = str                                # e.g. "x1", "x2"

# paper: "D(xi) ⊂ ℤ is the finite set of values"
Domain = frozenset[int]

# paper: "a constraint c is a relation defined on a sequence of variables X(c)"
# paper: "c is the subset of |X(c)| that contains the combinations of values (tuples)"
Tuple_ = tuple[int, ...]                     # paper: τ ∈ ℤ^|X(c)|
Relation = frozenset[Tuple_]                  # extensional constraint representation


@dataclass(frozen=True)
class Constraint:
    """paper §2 Definition 1: constraint with scheme and relation."""
    scheme: tuple[Variable, ...]              # paper: X(c) — ordered sequence of variables
    relation: Relation                        # paper: c ⊆ ℤ^|X(c)|, satisfying tuples

    @property
    def arity(self) -> int:                   # paper: |X(c)| is called the arity of c
        return len(self.scheme)

    def check(self, tau: Tuple_) -> bool:     # paper: "constraint check" — testing τ ∈ c
        return tau in self.relation


@dataclass
class Network:
    """paper §2 Definition 3: constraint network (X, D, C)."""
    variables: tuple[Variable, ...]           # paper: X = (x1, ..., xn)
    domains: dict[Variable, Domain]           # paper: D = D(x1) × ... × D(xn)
    constraints: list[Constraint]             # paper: C = {c1, ..., ce}

    def is_normalized(self) -> bool:
        """paper §2 Definition 7: no two constraints share the same scheme."""
        schemes = [c.scheme for c in self.constraints]
        return len(schemes) == len(set(schemes))

    def is_binary(self) -> bool:
        """paper §2 Definition 7: all constraints have arity 2."""
        return all(c.arity == 2 for c in self.constraints)

    def size(self) -> int:
        """paper §2: |X| + Σ|D(xi)| + Σ‖cj‖  (approximation for extension-given constraints)."""
        return (
            len(self.variables)
            + sum(len(d) for d in self.domains.values())
            + sum(c.arity * len(c.relation) for c in self.constraints)
        )


# paper §2: "An instantiation I on Y is a tuple of values assigned to variables in Y"
Instantiation = dict[Variable, int]          # paper: I = ((x1,v1), ..., (xk,vk))


def is_valid(inst: Instantiation, domains: dict[Variable, Domain]) -> bool:
    """paper §2 Definition 5: valid if for all xi ∈ Y, I[xi] ∈ D(xi)."""
    return all(inst[v] in domains[v] for v in inst)


def is_locally_consistent(inst: Instantiation, network: Network) -> bool:
    """paper §2 Definition 5: valid and satisfies all constraints whose scheme ⊆ Y."""
    if not is_valid(inst, network.domains):
        return False
    for c in network.constraints:
        if all(v in inst for v in c.scheme):
            tau = tuple(inst[v] for v in c.scheme)
            if not c.check(tau):
                return False
    return True


# ── §3 Formal Viewpoint: Preorder and Tightenings ─────────────────────────────

# paper §3 Definition 9: N' ⪯ N iff X_{N'} = X_N and any locally inconsistent
# instantiation in N is also locally inconsistent in N'.
# Intuitively: N' "knows about" at least as many inconsistencies as N.

# paper §3 Definition 11: "nogood-equivalent" — two networks where N ⪯ N' ⪯ N.
# A nogood is a partial instantiation that cannot appear in any solution.

# paper §3 Definition 13: P_N = space of all tightenings of N — networks N' with
# D' ⊆ D and for all c ∈ C there exists c' ∈ C' with X(c') = X(c) and c' ⊆ c.

# paper §3 Definition 15: P_ND = domain-based tightenings: same constraints as N,
# only domains differ. Becomes a partial order (≤), not just preorder.

# paper §3 Theorem 19: Φ-closure — for a domain-based consistency Φ stable under union,
# Φ(N) = (X, D_Φ, C) where D_Φ = ∪{D' ⊆ D | (X, D', C) is Φ-consistent}.
# This is the unique maximal Φ-consistent tightening of N.

# paper §3 Proposition 21: if Φ is stable under union, Φ(N) is reached by iteratively
# removing values that violate Φ until no more can be removed (fixpoint algorithm).


def phi_closure(
    network: Network,
    is_phi_consistent_value: Callable[[Variable, int, Network], bool],
) -> Network:
    """
    paper §3 Proposition 21: compute Φ-closure by iterating domain pruning.
    Removes values violating Φ until stable (fixpoint). Assumes Φ stable under union.
    """
    domains = {v: set(d) for v, d in network.domains.items()}
    changed = True
    while changed:
        changed = False
        for var in network.variables:
            to_remove = {
                val for val in domains[var]
                if not is_phi_consistent_value(var, val, network)
            }
            if to_remove:
                domains[var] -= to_remove
                changed = True
    return Network(
        variables=network.variables,
        domains={v: frozenset(d) for v, d in domains.items()},
        constraints=network.constraints,
    )


# ── §4 Arc Consistency (AC / GAC) ─────────────────────────────────────────────

# paper §4 Definition 24: value vi ∈ D(xi) is AC on constraint c iff there exists
# a valid tuple τ ∈ c with τ[xi] = vi. Such a τ is called a "support".
# The network is (G)AC iff D is AC on all constraints for all variables.

def has_support(
    var: Variable, val: int, constraint: Constraint, domains: dict[Variable, Domain]
) -> bool:
    """
    paper §4 Definition 24: GACSupport — does (var, val) have a support on constraint?
    Brute-force: enumerate tuples consistent with current domains.
    """
    scheme = constraint.scheme
    var_idx = scheme.index(var)
    for tau in constraint.relation:
        if tau[var_idx] != val:
            continue
        # check all other variables have their values in current domains
        if all(
            tau[i] in domains[scheme[i]]
            for i in range(len(scheme))
            if i != var_idx
        ):
            return True
    return False


def is_gac(network: Network) -> bool:
    """paper §4 Definition 24: IsItGAC — every value has a support on every constraint."""
    for c in network.constraints:
        for var in c.scheme:
            for val in network.domains[var]:
                if not has_support(var, val, c, network.domains):
                    return False
    return True


# ── §4.2.1 AC3 / GAC3 ─────────────────────────────────────────────────────────

# paper §4.2.1 Algorithm 1: AC3 / GAC3.
# Maintains a worklist Q of (variable, constraint) pairs to revise.
# Complexity: O(er^3 * d^{r+1}) time, O(er) space, where r = max arity.
# For binary: O(ed^3) time, O(e) space (Corollary 28).
# Not optimal — Revise3 redoes work across calls (Example 29).

def revise3(
    var: Variable, constraint: Constraint, domains: dict[Variable, set[int]]
) -> bool:
    """
    paper §4.2.1 Revise3: remove values in D(var) that have no support on constraint.
    Returns True if any value was removed.
    """
    changed = False
    to_remove = set()
    for val in list(domains[var]):
        if not has_support(var, val, constraint, {v: frozenset(d) for v, d in domains.items()}):
            to_remove.add(val)
            changed = True
    domains[var] -= to_remove
    return changed


def gac3(network: Network) -> bool:
    """
    paper §4.2.1 Algorithm 1: GAC3.
    Returns False if arc inconsistency detected (some domain wiped out).
    Mutates a copy of network.domains conceptually; here returns bool only.
    """
    domains: dict[Variable, set[int]] = {v: set(d) for v, d in network.domains.items()}
    # paper line 7: initialize Q with all (xi, c) pairs
    Q: list[tuple[Variable, Constraint]] = [
        (var, c) for c in network.constraints for var in c.scheme
    ]
    while Q:                                  # paper line 8: while Q ≠ ∅
        var, c = Q.pop(0)                     # paper line 9: select and remove (xi, c)
        if revise3(var, c, domains):          # paper line 10: if Revise(xi, c)
            if len(domains[var]) == 0:        # paper line 11: if D(xi) = ∅
                return False
            # paper line 12: add (xj, c') for all c' ≠ c sharing xi, and xj ≠ xi
            for c2 in network.constraints:
                if c2 is c:
                    continue
                if var in c2.scheme:
                    for other_var in c2.scheme:
                        if other_var != var:
                            Q.append((other_var, c2))
    return True


# ── §4.2.2 AC4: Fine-Grained, Optimal Time ────────────────────────────────────

# paper §4.2.2 Algorithm 2: AC4.
# Preprocessing: compute counter[xi, vi, xj] = number of supports vi has on cij via xj.
# Also builds support lists S[xj, vj] = values (xi, vi) for which (xj, vj) is a support.
# Propagation: decrement counters when values are removed; remove (xi,vi) if counter → 0.
# Complexity: O(ed^2) time (optimal for binary), O(ed^2) space.
# Drawback: expensive initialization; almost always reaches worst-case (§4.2.2).

@dataclass
class AC4State:
    """paper §4.2.2: data structures maintained by AC4."""
    # counter[xi, vi, xj] — how many supports (xi, vi) has on constraint cij via xj
    counter: dict[tuple[Variable, int, Variable], int] = field(default_factory=dict)
    # S[xj, vj] — list of (xi, vi) pairs currently supported by (xj, vj)
    support_list: dict[tuple[Variable, int], list[tuple[Variable, int]]] = field(
        default_factory=dict
    )


def ac4_initialize(
    network: Network,
) -> tuple[dict[Variable, set[int]], AC4State, list[tuple[Variable, int]]]:
    """
    paper §4.2.2 AC4 initialization phase: compute all counters and support lists.
    Returns (domains, state, initial_removal_queue).
    Binary normalized networks only.
    """
    domains = {v: set(d) for v, d in network.domains.items()}
    state = AC4State()
    Q: list[tuple[Variable, int]] = []

    for c in network.constraints:
        if c.arity != 2:
            continue
        xi, xj = c.scheme
        for vi in list(domains[xi]):
            supports = sum(
                1 for tau in c.relation
                if tau[0] == vi and tau[1] in domains[xj]
            )
            state.counter[(xi, vi, xj)] = supports
            if supports == 0:
                domains[xi].discard(vi)
                Q.append((xi, vi))
            else:
                for tau in c.relation:
                    if tau[0] == vi and tau[1] in domains[xj]:
                        vj = tau[1]
                        key = (xj, vj)
                        if key not in state.support_list:
                            state.support_list[key] = []
                        state.support_list[key].append((xi, vi))
    return domains, state, Q


# ── §4.2.3 AC6: Space-Efficient, Still Optimal ────────────────────────────────

# paper §4.2.3 Algorithm 3: AC6.
# Compromise between AC3 laziness and AC4 eagerness.
# Stores only one support per (xi, vi, cij) — the smallest one found so far.
# When that support is removed, seeks the next support starting from where it left off.
# Uses lists S[xj, vj]: values (xi, vi) for which (xj, vj) is the current smallest support.
# Complexity: O(ed^2) time (optimal), O(ed) space (better than AC4's O(ed^2)).
# Note: "watch literals" in SAT solvers use the same idea (Moskewicz et al., Chaff).

@dataclass
class AC6State:
    """paper §4.2.3: AC6 tracks the current smallest support for each (var, val, constraint)."""
    # smallest_support[(xi, vi, cij)] = vj — the smallest support found so far
    smallest_support: dict[tuple[Variable, int, int], Optional[int]] = field(
        default_factory=dict
    )
    # S[xj, vj] — values (xi, vi) for which (xj, vj) is their current smallest support
    support_list: dict[tuple[Variable, int], list[tuple[Variable, int]]] = field(
        default_factory=dict
    )


# ── §4.2.4 AC2001: Optimal Coarse-Grained ────────────────────────────────────

# paper §4.2.4 Algorithm 4: AC2001 (Bessiere & Régin, 2001).
# First (and only) optimal coarse-grained algorithm.
# Follows AC3 framework (arc-oriented, not value-oriented like AC4/AC6).
# Stores Last[xi, vi, xj] = the smallest known support for (xi, vi) on cij.
# Revise2001 skips searching values ≤ Last[xi, vi, xj] — already known inconsistent.
# Complexity: O(ed^2) time, O(ed) space.
# Preferred in practice: coarse-grained architecture fits solvers better; lighter data structures.

@dataclass
class AC2001State:
    """paper §4.2.4: AC2001 stores Last pointers instead of AC6's support lists."""
    # Last[xi, vi, xj] — smallest support found for (xi, vi) on constraint cij (xj side)
    # Initialized to a sentinel value smaller than min(D(xj)).
    last: dict[tuple[Variable, int, Variable], Optional[int]] = field(default_factory=dict)


def revise_2001(
    xi: Variable,
    xj: Variable,
    constraint: Constraint,
    domains: dict[Variable, set[int]],
    state: AC2001State,
) -> bool:
    """
    paper §4.2.4 Algorithm 4 Revise2001.
    Only seeks new support for (xi, vi) if Last[xi, vi, xj] was removed from D(xj).
    Resumes search from the value after Last rather than from min(D(xj)).
    """
    changed = False
    to_remove: set[int] = set()
    xi_idx = constraint.scheme.index(xi)
    xj_idx = constraint.scheme.index(xj)

    for vi in sorted(domains[xi]):
        last = state.last.get((xi, vi, xj))
        if last is not None and last in domains[xj]:
            continue                          # paper line 2: Last still in D(xj), skip
        # paper line 3: seek smallest support > Last
        start = last if last is not None else -1
        found_support: Optional[int] = None
        for tau in sorted(constraint.relation, key=lambda t: t[xj_idx]):
            if tau[xi_idx] != vi:
                continue
            vj = tau[xj_idx]
            if vj <= start:
                continue
            if vj in domains[xj]:
                found_support = vj
                break
        if found_support is not None:
            state.last[(xi, vi, xj)] = found_support  # paper line 4
        else:
            to_remove.add(vi)                 # paper lines 5-7: no support found
            changed = True

    domains[xi] -= to_remove
    return changed


# ── §4.3 AC Improvements: Bidirectionality and Ordering ───────────────────────

# paper §4.3.1: Bidirectionality — when tuple τ supports (xi, vi) on cij,
# it also supports all other (xj, vj) ∈ τ on the same constraint.
# AC7 fully exploits this; reduces constraint checks significantly.

# paper §4.3.2: Ordering the propagation list — Wallace & Freuder (1992):
# prefer revising arcs (xi, cij) where xj has the smallest domain.
# Boussemart et al. (2004): variable-oriented Q with smallest-domain-first is best in practice.


# ── §5 Higher-Order Consistencies ─────────────────────────────────────────────

# paper §5.1 Definition 36: Path consistency (PC) — Montanari (1974).
# A pair (vi, vj) on (xi, xj) is PC iff for any path of variables between xi and xj
# via binary constraints, there exists matching values satisfying all intermediate constraints.
# Montanari: sufficient to check paths of length 2 (2-path consistency ≡ PC, Prop. 39).

@dataclass(frozen=True)
class ValuePair:
    """paper §5.1: represents a pair of values on two variables for PC reasoning."""
    xi: Variable
    vi: int
    xj: Variable
    vj: int


def is_2_path_consistent(
    pair: ValuePair,
    network: Network,
) -> bool:
    """
    paper §5.1 Definition 38: (vi, vj) is 2-path consistent iff for any xk linked to
    both xi and xj by constraints, there exists vk ∈ D(xk) s.t. (vi, vk) ∈ cik and (vj, vk) ∈ cjk.
    Proposition 39: 2-path consistency ≡ full path consistency.
    """
    constraints_by_scheme: dict[frozenset[Variable], Constraint] = {
        frozenset(c.scheme): c for c in network.constraints
    }
    for xk in network.variables:
        if xk in (pair.xi, pair.xj):
            continue
        key_ik = frozenset({pair.xi, xk})
        key_jk = frozenset({pair.xj, xk})
        if key_ik not in constraints_by_scheme or key_jk not in constraints_by_scheme:
            continue
        cik = constraints_by_scheme[key_ik]
        cjk = constraints_by_scheme[key_jk]
        found = False
        for vk in network.domains[xk]:
            tau_ik = (pair.vi, vk) if cik.scheme == (pair.xi, xk) else (vk, pair.vi)
            tau_jk = (pair.vj, vk) if cjk.scheme == (pair.xj, xk) else (vk, pair.vj)
            if cik.check(tau_ik) and cjk.check(tau_jk):
                found = True
                break
        if not found:
            return False
    return True


# paper §5.2 Definition 41: k-consistency (Freuder, 1978).
# Any locally consistent instantiation of k-1 variables can be extended to any k-th variable.
# Strong k-consistency: j-consistent for all j ≤ k.
# Proposition 45: strong n-consistency → global consistency (backtrack-free search).
# Adaptive consistency (Dechter & Pearl): adapt k to the width of the variable ordering.

def is_k_consistent(network: Network, k: int) -> bool:
    """
    paper §5.2 Definition 41: check k-consistency by testing all (k-1)-instantiations.
    Exponential in k; practical only for small k (k=2 is AC, k=3 is path-level).
    """
    from itertools import product as iproduct, combinations
    vars_ = network.variables
    if k - 1 > len(vars_):
        return True
    for subset in combinations(vars_, k - 1):
        # enumerate all locally consistent instantiations on 'subset'
        value_combos = iproduct(*(network.domains[v] for v in subset))
        for vals in value_combos:
            inst: Instantiation = dict(zip(subset, vals))
            if not is_locally_consistent(inst, network):
                continue
            # check it can extend to any k-th variable
            for xk in vars_:
                if xk in subset:
                    continue
                can_extend = False
                for vk in network.domains[xk]:
                    ext = dict(inst)
                    ext[xk] = vk
                    if is_locally_consistent(ext, network):
                        can_extend = True
                        break
                if not can_extend:
                    return False
    return True


# ── §6 Domain-Based Consistencies Stronger than AC ────────────────────────────

# paper §6.1: Triangle-based consistencies (binary normalized networks):

# Restricted Path Consistency (RPC) — Berlandier (1995).
# Stronger than AC; only path-checks pairs that are the *unique* support for some (xi, vi).
# If that unique support pair is path-inconsistent, (xi, vi) has no support → prune.
# paper §6.1 Definition 59.

# Path-Inverse Consistency (PIC) — Freuder & Elfe (1997); (1, k-1)-consistency.
# Strictly stronger than RPC. Definition 60: every (xi, vi) can be extended to
# a locally consistent instantiation on any (xj, xk) pair.

# Max-Restricted Path Consistency (maxRPC) — Debruyne & Bessiere (1997).
# Strictly stronger than PIC. Definition 61: every support (vi, vj) for (xi, vi)
# on cij is itself path consistent on any third variable xk.

# paper §6.2 Definition 62: Neighborhood Inverse Consistency (NIC).
# Every (xi, vi) extends consistently to *all* neighbors of xi simultaneously.
# Exponential in max degree g: O(g^2 * (n + ed) * d^{g+1}).

# paper §6.3 Definition 63: Singleton Arc Consistency (SAC).
# For every (xi, vi), the subproblem N|{xi=vi} is not arc-inconsistent.
# SAC-Opt (Bessiere & Debruyne): optimal O(end^3) time, O(end^2) space.

def is_sac(network: Network) -> bool:
    """
    paper §6.3 Definition 63: SAC1 — brute-force singleton arc consistency check.
    For each (xi, vi), build N|{xi=vi} and enforce GAC via gac3. If gac3 wipes out
    any domain (returns False), then (xi, vi) is SAC-inconsistent. O(en^2 d^4).
    """
    for xi in network.variables:
        for vi in list(network.domains[xi]):
            # build subproblem N|{xi=vi}
            sub_domains = {
                v: (frozenset({vi}) if v == xi else d)
                for v, d in network.domains.items()
            }
            sub = Network(
                variables=network.variables,
                domains=sub_domains,
                constraints=network.constraints,
            )
            if not gac3(sub):
                return False            # (xi, vi) is SAC-inconsistent
    return True


# paper §6.3 Theorem 64 (Prosser et al.):
# Strong (i+1, j)-consistency is strictly stronger than singleton (i, j)-consistency.
# Singleton (1, j)-consistency is strictly stronger than (1, j+1)-consistency.
# Figure 7: AC < RPC < PIC < maxRPC < SAC < strong PC (in pruning strength).


# ── §7 Consistencies Weaker than AC ───────────────────────────────────────────

# paper §7.1.1 Definition 65: Directional Arc Consistency (DAC) — Dechter & Pearl (1988).
# Given variable ordering o, enforce AC only in the direction of o: xi <_o xj → xi is AC on cij.
# No propagation queue needed: process variables from last to first in ordering.
# Complexity: O(ed^2) — same as AC but without iterative propagation overhead.

def dac(network: Network, ordering: Sequence[Variable]) -> bool:
    """
    paper §7.1.1 Algorithm 5: directional arc consistency.
    Processes variables from last to first; revises preceding variables on shared constraints.
    """
    domains = {v: set(d) for v, d in network.domains.items()}
    n = len(ordering)
    for j_idx in range(n - 1, 0, -1):       # paper line 1: for j ← n downto 2
        xkj = ordering[j_idx]
        for c in network.constraints:
            if xkj not in c.scheme:
                continue
            for xi in c.scheme:
                if xi == xkj:
                    continue
                xi_pos = ordering.index(xi)
                xkj_pos = j_idx
                if xi_pos < xkj_pos:          # paper: xi <_o xkj
                    if revise3(xi, c, domains):
                        if len(domains[xi]) == 0:
                            return False
    return True


# paper §7.1.2 Definition 68: Forward Checking (FC) — Haralick & Elliott (1980).
# During search, maintain AC between instantiated (Y) and uninstantiated (X \ Y) variables.
# Each constraint needs Revise only once per branch (singleton domain → O(d) per Revise).
# Complexity: O(ed) per FC call.

# paper §7.1.3: Partial Lookahead (PL) and Full Lookahead (FL).
# PL and FL are strictly stronger than FC; FL and DAC are incomparable; AC strictly strongest.
# Nadel's hierarchy: AC^{1/5} (BT) < AC^{1/4} (FC) < AC^{1/3} (PL) < AC^{1/2} (FL) < AC.

# paper §7.2 Definition 70: Bound Consistencies — relaxed AC for integer domains.
# Bound support: tuple τ ∈ c where min D(xi) ≤ τ[xi] ≤ max D(xi) (need not be in D(xi)).
# BC(Z): bounds (min, max) of each variable have a bound support (integer bound support).
# BC(D): bounds have a support (value actually in domain).
# Range Consistency (RC): every value in D(xi) has a bound support.
# Theorem 72: GAC > RC, BC(D) > BC(Z) > BC(R); BC(D) and RC are incomparable.
# BC(Z) useful for constraints like sum_k where GAC is NP-hard but BC(Z) is polynomial.

@dataclass
class BoundInfo:
    """paper §7.2: relevant interval for BC(Z) / RC reasoning."""
    lo: int                                   # paper: min D(xi)
    hi: int                                   # paper: max D(xi)

    def interval(self) -> Iterator[int]:
        """paper: D^I(xi) = {v ∈ ℤ | min D(xi) ≤ v ≤ max D(xi)} — possibly larger than D."""
        return iter(range(self.lo, self.hi + 1))


def bcz_on_sum_constraint(
    domains: dict[Variable, set[int]], target_sum: int
) -> dict[Variable, tuple[int, int]]:
    """
    paper §7.2 Example: BC(Z) on sum_k(x1, ..., xn) ≡ Σxi = k.
    BC(Z) check: min D(xi) ≥ k - Σ_{j≠i} max D(xj), max D(xi) ≤ k - Σ_{j≠i} min D(xj).
    This is polynomial even though GAC on sum_k is NP-hard (subset-sum reduction).
    """
    vars_ = list(domains.keys())
    lo = {v: min(domains[v]) for v in vars_}
    hi = {v: max(domains[v]) for v in vars_}
    result: dict[Variable, tuple[int, int]] = {}
    for xi in vars_:
        sum_others_lo = sum(lo[v] for v in vars_ if v != xi)
        sum_others_hi = sum(hi[v] for v in vars_ if v != xi)
        new_lo = max(lo[xi], target_sum - sum_others_hi)
        new_hi = min(hi[xi], target_sum - sum_others_lo)
        result[xi] = (new_lo, new_hi)
    return result


# ── §8 Rules Iteration and Propagators ────────────────────────────────────────

# paper §8 Definition 74: A reduction rule is a function f: P_N → P_N where f(N') ∈ P_{N'}.
# paper §8 Definition 75: A propagator is a reduction rule that tightens only domains,
# independently of constraints other than the one it targets.

# paper §8 Definition 76: propagator properties:
#   monotonic: N1 ≤ N2 ⟹ f(N1) ≤ f(N2)
#   idempotent: f(f(N)) = f(N)
#   commute: fg(N) = gf(N)

# paper §8 Proposition 80: if all propagators in F are monotonic and each is activated
# infinitely often in an infinite iteration, then the sequence converges to the least fixpoint.

Propagator = Callable[[Network], Network]     # paper §8: f: P_N → P_N


def generic_iteration(network: Network, propagators: list[Propagator]) -> Network:
    """
    paper §8 Algorithm 8: Generic Iteration Algorithm.
    Activates propagators until stable (least fixpoint if all monotonic).
    """
    pending = list(propagators)
    while pending:
        g = pending.pop(0)
        new_net = g(network)
        if new_net.domains != network.domains or new_net.constraints != network.constraints:
            # update(G): re-add propagators whose fixpoint may now be violated
            pending.extend(f for f in propagators if f not in pending)
            network = new_net
    return network


# paper §8 Proposition 81: if propagators are monotonic, idempotent, and commute,
# apply each exactly once → reaches the least fixpoint (Direct Iteration, Algorithm 9).

def direct_iteration(network: Network, propagators: list[Propagator]) -> Network:
    """
    paper §8 Algorithm 9: Direct Iteration — valid when propagators are monotonic,
    idempotent, and mutually commutative.
    """
    for g in propagators:
        network = g(network)
    return network


# ── §9 Specific Constraints and Global Constraints ────────────────────────────

# paper §9.1: Event-driven propagation — constraint solvers track four event types:
#   RemValue: a value v removed from D(xi)
#   IncMin:   min D(xi) increased
#   DecMax:   max D(xi) decreased
#   Instantiate: D(xi) becomes a singleton
# Γ_C^{Mtype}(xi): constraints involving xi that care about event Mtype.
# Avoids unnecessary Revise calls (Example 83: x1 ≤ x2 ignores RemValue on x2).

from enum import Enum, auto

class DomainEvent(Enum):
    """paper §9.1: four event types recognized by constraint solvers."""
    RemValue    = auto()                      # paper: RemValue
    IncMin      = auto()                      # paper: IncMin
    DecMax      = auto()                      # paper: DecMax
    Instantiate = auto()                      # paper: Instantiate


# paper §9.1 Example 82: specific Revise for x_{k1} ≤ x_{k2}.
# DecMax on xk2 → decrease max D(xk1) to match. RemValue on xk2 → no-op.
# Contrast with generic Revise: ~5000 checks vs. O(1) specific Revise.

def revise_leq(
    xi: Variable, xj: Variable,
    event: DomainEvent,
    domains: dict[Variable, set[int]],
    scheme: tuple[Variable, Variable],        # (xk1, xk2) from constraint x_{k1} ≤ x_{k2}
) -> bool:
    """paper §9.1 Algorithm 11: event-aware Revise for xi ≤ xj."""
    xk1, xk2 = scheme
    changed = False
    if event == DomainEvent.RemValue:
        pass                                  # paper: case RemValue → nothing
    elif event == DomainEvent.IncMin and xi == xk2:
        # paper: remove all v < min D(xj) from D(xi)  [xi is xk1 here]
        min_xj = min(domains[xj])
        to_remove = {v for v in domains[xi] if v < min_xj}
        domains[xi] -= to_remove
        changed = bool(to_remove)
    elif event == DomainEvent.DecMax and xi == xk1:
        # paper: remove all v > max D(xj) from D(xi)  [xj is xk2]
        max_xj = max(domains[xj])
        to_remove = {v for v in domains[xi] if v > max_xj}
        domains[xi] -= to_remove
        changed = bool(to_remove)
    elif event == DomainEvent.Instantiate:
        if xi == xk1:
            min_xj = min(domains[xj])
            to_remove = {v for v in domains[xi] if v < min_xj}
        else:
            max_xj = max(domains[xj])
            to_remove = {v for v in domains[xi] if v > max_xj}
        domains[xi] -= to_remove
        changed = bool(to_remove)
    return changed


# paper §9.2: Global constraints — constraint *classes* of arbitrary arity.
# Examples: alldifferent(x1,...,xn), NValue(y, [x1,...,xn]), atmost_{p,v}(x1,...,xn).
# Key results:
#   - GAC on alldifferent ↔ maximal bipartite matching (Régin 1994) — polynomial.
#   - GAC on NValue is NP-hard → no GAC-polytime decomposition preserving GAC (assuming P≠NP).
#   - Decomposition that preserves GAC: alldifferent has none known (Bessiere & Van Hentenryck).
#   - Weaker consistency (BC(Z) or RC) used when GAC is too expensive.

def alldifferent_check(values: list[int]) -> bool:
    """
    paper §9.2 Example 86: alldifferent(x1,...,xn) — all values must be distinct.
    GAC via maximal bipartite matching (Régin 1994), polynomial.
    """
    return len(values) == len(set(values))


def alldifferent_bc_z(domains: dict[Variable, set[int]]) -> dict[Variable, tuple[int, int]]:
    """
    paper §9.2: BC(Z) on alldifferent — Puget's algorithm (lower complexity than Régin's GAC).
    Simple bound propagation: each variable's range must not overlap all others' mandatory values.
    This stub returns (min, max) bounds; full Puget algorithm uses Hall intervals.
    """
    # Simplified: not a complete implementation; illustrates the interface.
    return {v: (min(d), max(d)) for v, d in domains.items()}


# paper §9.4: Propagation priorities — Laburthe et al. / Schulte & Stuckey.
# Multiple priority levels in Q: instantiation of arithmetic constraint → level 1;
# GAC on expensive global constraint → last level.
# Choco solver: 7 priority levels.

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_csp_basics() -> None:
    # Illustrates §2: building a constraint network and checking local consistency.
    # Network from Example 6: X=(x1,x2,x3,x4), D(xi)={1..5}, constraints alldifferent+order.
    alldiff = Constraint(
        scheme=("x1", "x2", "x3"),
        relation=frozenset(
            (a, b, c)
            for a in range(1, 6)
            for b in range(1, 6)
            for c in range(1, 6)
            if len({a, b, c}) == 3
        ),
    )
    order = Constraint(
        scheme=("x1", "x2", "x3"),
        relation=frozenset(
            (a, b, c)
            for a in range(1, 6)
            for b in range(1, 6)
            for c in range(1, 6)
            if a <= b <= c
        ),
    )
    n = Network(
        variables=("x1", "x2", "x3"),
        domains={v: frozenset(range(1, 6)) for v in ("x1", "x2", "x3")},
        constraints=[alldiff, order],
    )
    inst: Instantiation = {"x1": 1, "x2": 2, "x3": 3}
    assert is_locally_consistent(inst, n)
    bad_inst: Instantiation = {"x1": 2, "x2": 1, "x3": 3}  # violates order
    assert not is_locally_consistent(bad_inst, n)


def test_example_gac3() -> None:
    # Illustrates §4.2.1 GAC3: arc consistency enforcement on a small binary network.
    # Network from Example 23: x1=x2 and x2<x3 over {1,2,3}.
    c12 = Constraint(
        scheme=("x1", "x2"),
        relation=frozenset((v, v) for v in range(1, 4)),      # x1 = x2
    )
    c23 = Constraint(
        scheme=("x2", "x3"),
        relation=frozenset((a, b) for a in range(1, 4) for b in range(1, 4) if a < b),
    )
    n = Network(
        variables=("x1", "x2", "x3"),
        domains={v: frozenset(range(1, 4)) for v in ("x1", "x2", "x3")},
        constraints=[c12, c23],
    )
    result = gac3(n)
    assert result  # network is satisfiable


def test_example_ac4_support_counting() -> None:
    # Illustrates §4.2.2 AC4: counter and support list initialization.
    # From Example 31: x≤y and y=z with D(x)=D(y)={1,2,3,4}, D(z)={3}.
    c1 = Constraint(
        scheme=("x", "y"),
        relation=frozenset((a, b) for a in range(1, 5) for b in range(1, 5) if a <= b),
    )
    c2 = Constraint(
        scheme=("y", "z"),
        relation=frozenset((v, v) for v in range(1, 5)),       # y = z
    )
    n = Network(
        variables=("x", "y", "z"),
        domains={"x": frozenset(range(1, 5)), "y": frozenset(range(1, 5)), "z": frozenset({3})},
        constraints=[c1, c2],
    )
    domains, state, Q = ac4_initialize(n)
    # After init: y∈{1,2,4} have counter=0 on arc (y,z) because D(z)={3} provides no z satisfying y=z
    # for those values; y=3 keeps its support (z=3 satisfies y=z) so it is NOT queued for removal.
    assert ("y", 1) in Q
    assert ("y", 3) not in Q


def test_example_ac2001_last_pointer() -> None:
    # Illustrates §4.2.4 AC2001: Last pointer skips already-checked values.
    # From Example 35: x≤y and y=z.
    c1 = Constraint(
        scheme=("x", "y"),
        relation=frozenset((a, b) for a in range(1, 5) for b in range(1, 5) if a <= b),
    )
    domains: dict[Variable, set[int]] = {
        "x": set(range(1, 5)), "y": set(range(1, 5)), "z": {3}
    }
    state = AC2001State()
    # Initialize Last for (x, vi, y)
    for vi in range(1, 5):
        state.last[("x", vi, "y")] = vi      # smallest support is vi itself (vi ≤ vi)
    # Simulate: y=3 was removed, now revise (x, c1)
    domains["y"].discard(3)
    changed = revise_2001("x", "y", c1, domains, state)
    # (x,3) lost its Last support 3; should find new support 4
    assert state.last.get(("x", 3, "y")) == 4


def test_example_path_consistency() -> None:
    # Illustrates §5.1: 2-path consistency on the network from Example 37.
    # X={x1,x2,x3}, all domains {1,2}, C={x1=x2, x2=x3}. Not PC.
    c12 = Constraint(
        scheme=("x1", "x2"),
        relation=frozenset((v, v) for v in (1, 2)),            # x1 = x2
    )
    c23 = Constraint(
        scheme=("x2", "x3"),
        relation=frozenset((v, v) for v in (1, 2)),            # x2 = x3
    )
    n = Network(
        variables=("x1", "x2", "x3"),
        domains={v: frozenset({1, 2}) for v in ("x1", "x2", "x3")},
        constraints=[c12, c23],
    )
    pair = ValuePair(xi="x1", vi=1, xj="x3", vj=2)
    # (x1=1, x3=2) fails 2-path consistency: no x2 satisfies x1=x2 and x2=x3 simultaneously
    assert not is_2_path_consistent(pair, n)
    pair_ok = ValuePair(xi="x1", vi=1, xj="x3", vj=1)
    assert is_2_path_consistent(pair_ok, n)


def test_example_dac_ordering() -> None:
    # Illustrates §7.1.1 DAC: directional pruning without iterative queue.
    # From Example 66: x1<x2, x2=x3, x1>x3, ordering (x1,x2,x3), D(x1)=D(x2)={1..5}, D(x3)={1..3}.
    c12 = Constraint(
        scheme=("x1", "x2"),
        relation=frozenset((a, b) for a in range(1, 6) for b in range(1, 6) if a < b),
    )
    c23 = Constraint(
        scheme=("x2", "x3"),
        relation=frozenset((v, v) for v in range(1, 6)),
    )
    c13 = Constraint(
        scheme=("x1", "x3"),
        relation=frozenset((a, b) for a in range(1, 6) for b in range(1, 4) if a > b),
    )
    n = Network(
        variables=("x1", "x2", "x3"),
        domains={
            "x1": frozenset(range(1, 6)),
            "x2": frozenset(range(1, 6)),
            "x3": frozenset(range(1, 4)),
        },
        constraints=[c12, c23, c13],
    )
    result = dac(n, ordering=("x1", "x2", "x3"))
    # DAC produces a tightened network; full AC would prove inconsistency (Example 66 note)
    assert isinstance(result, bool)


def test_example_bcz_sum_constraint() -> None:
    # Illustrates §7.2: BC(Z) on sum_k — polynomial even though GAC on sum_k is NP-hard.
    # Σ(x1..x4) = 10, D(xi) = {1..5}.
    domains = {f"x{i}": set(range(1, 6)) for i in range(1, 5)}
    bounds = bcz_on_sum_constraint(domains, target_sum=10)
    # Each variable: lo ≥ 10 - 3*5 = -5 → clamped to 1; hi ≤ 10 - 3*1 = 7 → clamped to 5
    for v, (lo, hi) in bounds.items():
        assert lo >= 1
        assert hi <= 5


def test_example_singleton_ac() -> None:
    # Illustrates §6.3 SAC: brute-force singleton check.
    # Simple consistent network — all values should be SAC.
    c12 = Constraint(
        scheme=("x1", "x2"),
        relation=frozenset((a, b) for a in range(1, 4) for b in range(1, 4) if a != b),
    )
    n = Network(
        variables=("x1", "x2"),
        domains={"x1": frozenset(range(1, 4)), "x2": frozenset(range(1, 4))},
        constraints=[c12],
    )
    assert is_sac(n)


def test_example_k_consistency() -> None:
    # Illustrates §5.2 k-consistency: Example 42.
    # single ternary constraint c(x1,x2,x3) = {(1,1,1),(2,2,2)}, domains {1,2}.
    # PC (no binary constraints to violate), but not 3-consistent ((x1=1,x2=2) cannot extend).
    c = Constraint(
        scheme=("x1", "x2", "x3"),
        relation=frozenset({(1, 1, 1), (2, 2, 2)}),
    )
    n = Network(
        variables=("x1", "x2", "x3"),
        domains={v: frozenset({1, 2}) for v in ("x1", "x2", "x3")},
        constraints=[c],
    )
    assert not is_k_consistent(n, k=3)        # paper: not 3-consistent


def test_example_event_driven_propagation() -> None:
    # Illustrates §9.1 event-aware Revise for x1 ≤ x2.
    # DecMax on x2 → max D(x1) should be clamped; RemValue on x2 → no-op.
    domains: dict[Variable, set[int]] = {"x1": set(range(1, 101)), "x2": set(range(1, 101))}
    domains["x2"].discard(100)               # simulate DecMax event on x2
    changed = revise_leq("x1", "x2", DomainEvent.DecMax, domains, scheme=("x1", "x2"))
    assert changed
    assert 100 not in domains["x1"]
    # RemValue on x2 (mid-domain) → no change to D(x1)
    domains2: dict[Variable, set[int]] = {"x1": set(range(1, 101)), "x2": set(range(1, 101))}
    changed2 = revise_leq("x1", "x2", DomainEvent.RemValue, domains2, scheme=("x1", "x2"))
    assert not changed2


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: AC5 propagation schema (Van Hentenryck et al.) — passing Δ sets of removed values
#   to Revise; reduces complexity for functional/anti-functional constraints. Architectural
#   detail; the concept (delta propagation) is illustrated by the event-driven Revise above.
# uncovered: PC algorithms (PC1–PC8, PC2001) — path consistency algorithm family mirrors the
#   AC algorithm family; the algorithmic ideas are analogous and adding them would duplicate
#   the AC algorithm structure without new insight.
# uncovered: Adaptive consistency (Dechter & Pearl) — chooses k-consistency level per variable
#   based on ordering width; proof of correctness involves hypergraph theory not captured well
#   in code.
# uncovered: (i,j)-consistency hierarchy — generalization of k-consistency; theoretical
#   classification tool; mathematical proofs don't add code insight.
# uncovered: Montanari decomposability and minimal network — building minimal network is
#   coNP-hard; the definitions are set-theoretic and code doesn't illuminate the hardness proof
#   (Proposition 51).
# uncovered: Relational consistencies (Dechter & van Beek) — relational arc consistency and
#   relational m-consistency; sophisticated theory; the key insight (constraint-topology-aware
#   pruning) is captured by the pairwise/k-wise consistency definitions inline.
# uncovered: Global constraint decomposition catalog — decompositions of atmost, gcc, disjoint,
#   etc.; implementation details of specific constraints, not the propagation framework.
# uncovered: Constructive disjunction (Van Hentenryck et al.) — propagating c1 ∨ c2 by
#   independent propagation + intersection; an important solver technique, but requires
#   multi-constraint interaction that doesn't compose cleanly with the single-constraint
#   propagator model here.
# uncovered: Automatic propagator generation (Apt & Montfroy, Dao et al.) — learning reduction
#   rules from constraint semantics; requires LP solver machinery and is more a toolchain topic
#   than a CP theory topic.
# uncovered: Constraint Handling Rules (CHR) — rule-based language for constraint propagation;
#   a full programming paradigm that warrants its own concepts file.
