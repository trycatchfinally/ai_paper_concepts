"""
DeepCoder: Learning to Write Programs
Balog, Gaunt, Brockschmidt, Nowozin, Tarlow — Microsoft Research / Cambridge, 2016 (ICLR 2017)
arXiv:1611.01989

NOTE: Learning artifact only. Illustrates the paper's core ideas through typed, runnable Python.
      Not a faithful reimplementation of the trained neural network or the full search infrastructure.
      All numpy usage is limited to array manipulation; no ML frameworks.
"""
from __future__ import annotations

# fmt: off

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DSL  — Domain Specific Language
# ─────────────────────────────────────────────────────────────────────────────

# A DSL value is either a singleton integer or an integer array.
Value = Union[int, list[int]]

# Every first-order function has this signature.
FirstOrderFn = Callable[..., Value]


# Each higher-order function additionally takes a lambda.
@dataclass(frozen=True)
class Lambda:
    """A named lambda drawn from the DSL's fixed vocabulary."""
    name: str
    fn: Callable[[int], int]

    def __repr__(self) -> str:
        return self.name


# Fixed lambda vocabulary (subset shown in the paper).
LAMBDAS: dict[str, Lambda] = {
    "+1":   Lambda("+1",   lambda x: x + 1),
    "-1":   Lambda("-1",   lambda x: x - 1),
    "*2":   Lambda("*2",   lambda x: x * 2),
    "/2":   Lambda("/2",   lambda x: x // 2),
    "*-1":  Lambda("*-1",  lambda x: -x),
    "**2":  Lambda("**2",  lambda x: x * x),
    "*3":   Lambda("*3",   lambda x: x * 3),
    "/3":   Lambda("/3",   lambda x: x // 3),
    "*4":   Lambda("*4",   lambda x: x * 4),
    "/4":   Lambda("/4",   lambda x: x // 4),
    ">0":   Lambda(">0",   lambda x: int(x > 0)),
    "<0":   Lambda("<0",   lambda x: int(x < 0)),
    "%2==0": Lambda("%2==0", lambda x: int(x % 2 == 0)),
    "%2==1": Lambda("%2==1", lambda x: int(x % 2 == 1)),
    "+":    Lambda("+",    lambda x: x),        # placeholder; ZIPWITH uses binary
    "-":    Lambda("-",    lambda x: x),
    "*":    Lambda("*",    lambda x: x),
    "MIN":  Lambda("MIN",  lambda x: x),
    "MAX":  Lambda("MAX",  lambda x: x),
}

# Binary lambdas for ZIPWITH / SCANL1.
BinaryLambda = Callable[[int, int], int]
BINARY_LAMBDAS: dict[str, BinaryLambda] = {
    "+":   lambda a, b: a + b,
    "-":   lambda a, b: a - b,
    "*":   lambda a, b: a * b,
    "MIN": lambda a, b: min(a, b),
    "MAX": lambda a, b: max(a, b),
}


def dsl_head(xs: list[int]) -> int:           return xs[0]
def dsl_last(xs: list[int]) -> int:           return xs[-1]
def dsl_take(n: int, xs: list[int]) -> list[int]: return xs[:n]
def dsl_drop(n: int, xs: list[int]) -> list[int]: return xs[n:]
def dsl_access(n: int, xs: list[int]) -> int: return xs[n]
def dsl_minimum(xs: list[int]) -> int:        return min(xs)
def dsl_maximum(xs: list[int]) -> int:        return max(xs)
def dsl_reverse(xs: list[int]) -> list[int]:  return xs[::-1]
def dsl_sort(xs: list[int]) -> list[int]:     return sorted(xs)
def dsl_sum(xs: list[int]) -> int:            return sum(xs)
def dsl_map(lam: Lambda, xs: list[int]) -> list[int]:
    return [lam.fn(x) for x in xs]
def dsl_filter(lam: Lambda, xs: list[int]) -> list[int]:
    return [x for x in xs if lam.fn(x)]
def dsl_count(lam: Lambda, xs: list[int]) -> int:
    return sum(1 for x in xs if lam.fn(x))
def dsl_zipwith(op: str, xs: list[int], ys: list[int]) -> list[int]:
    f = BINARY_LAMBDAS[op]
    return [f(a, b) for a, b in zip(xs, ys)]
def dsl_scanl1(op: str, xs: list[int]) -> list[int]:
    f = BINARY_LAMBDAS[op]
    result: list[int] = []
    acc = xs[0]
    result.append(acc)
    for x in xs[1:]:
        acc = f(acc, x)
        result.append(acc)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Program representation and interpreter
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Instruction:
    """One line in a DSL program: result_var <- fn_name [lambda] arg1 [arg2]."""
    result_var: str
    fn_name: str
    args: list[str]          # variable names for positional args
    lambda_name: Optional[str] = None  # higher-order functions carry a lambda


@dataclass
class Program:
    """A sequence of DSL instructions with named input variables."""
    input_vars: list[str]
    instructions: list[Instruction]

    @property
    def output_var(self) -> str:
        """Output is the last assigned variable."""
        return self.instructions[-1].result_var

    @property
    def length(self) -> int:
        return len(self.instructions)

    def function_set(self) -> set[str]:
        """All function names appearing anywhere in the program."""
        return {instr.fn_name for instr in self.instructions}


def execute(prog: Program, inputs: dict[str, Value]) -> Value:
    """Interpret a Program given concrete input bindings."""
    env: dict[str, Value] = dict(inputs)
    for instr in prog.instructions:
        fn = instr.fn_name
        args: list[Value] = [env[a] for a in instr.args]
        lam_name = instr.lambda_name

        if fn == "HEAD":      result: Value = dsl_head(args[0])       # type: ignore[arg-type]
        elif fn == "LAST":    result = dsl_last(args[0])               # type: ignore[arg-type]
        elif fn == "TAKE":    result = dsl_take(args[0], args[1])      # type: ignore[arg-type]
        elif fn == "DROP":    result = dsl_drop(args[0], args[1])      # type: ignore[arg-type]
        elif fn == "ACCESS":  result = dsl_access(args[0], args[1])    # type: ignore[arg-type]
        elif fn == "MINIMUM": result = dsl_minimum(args[0])            # type: ignore[arg-type]
        elif fn == "MAXIMUM": result = dsl_maximum(args[0])            # type: ignore[arg-type]
        elif fn == "REVERSE": result = dsl_reverse(args[0])            # type: ignore[arg-type]
        elif fn == "SORT":    result = dsl_sort(args[0])               # type: ignore[arg-type]
        elif fn == "SUM":     result = dsl_sum(args[0])                # type: ignore[arg-type]
        elif fn == "MAP":
            assert lam_name is not None
            result = dsl_map(LAMBDAS[lam_name], args[0])               # type: ignore[arg-type]
        elif fn == "FILTER":
            assert lam_name is not None
            result = dsl_filter(LAMBDAS[lam_name], args[0])            # type: ignore[arg-type]
        elif fn == "COUNT":
            assert lam_name is not None
            result = dsl_count(LAMBDAS[lam_name], args[0])             # type: ignore[arg-type]
        elif fn == "ZIPWITH":
            assert lam_name is not None
            result = dsl_zipwith(lam_name, args[0], args[1])           # type: ignore[arg-type]
        elif fn == "SCANL1":
            assert lam_name is not None
            result = dsl_scanl1(lam_name, args[0])                     # type: ignore[arg-type]
        else:
            raise ValueError(f"Unknown function: {fn}")

        env[instr.result_var] = result

    return env[prog.output_var]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Attributes — binary function presence vector
# ─────────────────────────────────────────────────────────────────────────────

# The paper's attribute function A(P) is a binary vector: is function f
# present anywhere in program P?  C = 34 total (functions + lambdas).
ALL_FUNCTIONS: list[str] = [
    "HEAD", "LAST", "TAKE", "DROP", "ACCESS",
    "MINIMUM", "MAXIMUM", "REVERSE", "SORT", "SUM",
    "MAP", "FILTER", "COUNT", "ZIPWITH", "SCANL1",
]

@dataclass(frozen=True)
class ProgramAttributes:
    """Binary attribute vector for a program (presence of each function)."""
    vector: tuple[int, ...]   # length == len(ALL_FUNCTIONS)

    @staticmethod
    def from_program(prog: Program) -> "ProgramAttributes":
        fn_set = prog.function_set()
        vec = tuple(int(fn in fn_set) for fn in ALL_FUNCTIONS)
        return ProgramAttributes(vector=vec)

    def __repr__(self) -> str:
        present = [f for f, v in zip(ALL_FUNCTIONS, self.vector) if v]
        return f"ProgramAttributes({present})"


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Neural network mock — predicts per-function marginal probabilities
# ─────────────────────────────────────────────────────────────────────────────

# In the real system the encoder is a 3-hidden-layer feedforward net (K=256,
# sigmoid activations) over integer embeddings (E=20), pooled across M=5
# input-output examples.  Here we model its outputs as a probability vector.

@dataclass
class NeuralPrediction:
    """Simulated neural network output: P(function f in program | examples)."""
    function_names: list[str]
    probabilities: np.ndarray   # shape (C,), values in [0, 1]

    def ranked(self) -> list[tuple[str, float]]:
        """Functions sorted by descending predicted probability."""
        order = np.argsort(-self.probabilities)
        return [(self.function_names[i], float(self.probabilities[i])) for i in order]


def mock_neural_predict(
    io_examples: list[tuple[dict[str, Value], Value]],
    true_attrs: ProgramAttributes,
    noise: float = 0.1,
    rng: Optional[random.Random] = None,
) -> NeuralPrediction:
    """
    Simulate a trained neural network by starting from the ground-truth
    attribute vector and adding calibrated noise. A real network learns
    to extract cues from input-output patterns (sorted output, all-negative
    values, multiples of 4, etc.).
    """
    if rng is None:
        rng = random.Random(42)
    probs = np.array([float(v) for v in true_attrs.vector], dtype=np.float64)
    noise_vec = np.array([rng.gauss(0, noise) for _ in probs])
    probs = np.clip(probs + noise_vec, 0.01, 0.99)
    return NeuralPrediction(function_names=list(ALL_FUNCTIONS), probabilities=probs)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Search — DFS and Sort-and-Add enumeration
# ─────────────────────────────────────────────────────────────────────────────

InputOutput = tuple[dict[str, Value], Value]


def _program_consistent(prog: Program, examples: list[InputOutput]) -> bool:
    """True iff the program matches every input-output example."""
    try:
        return all(execute(prog, inp) == out for inp, out in examples)
    except (IndexError, ZeroDivisionError, ValueError, TypeError, AttributeError):
        return False


@dataclass
class SearchStats:
    """Tracks how many programs were evaluated during search."""
    programs_evaluated: int = 0
    found: bool = False
    solution: Optional[Program] = None


def _enumerate_programs(
    input_vars: list[str],
    max_length: int,
    active_fns: list[str],
) -> "list[Program]":
    """
    Brute-force enumerate all programs up to max_length using active_fns.
    Only generates single-input programs for simplicity (paper uses up to 2).
    """
    candidates: list[Program] = []

    def _build(prefix: list[Instruction], depth: int) -> None:
        if depth == 0:
            if prefix:
                candidates.append(Program(input_vars=input_vars, instructions=list(prefix)))
            return
        # Assign next result variable name.
        var = chr(ord("b") + len(prefix))  # b, c, d, …
        available = list(input_vars) + [instr.result_var for instr in prefix]

        for fn in active_fns:
            if fn in {"HEAD", "LAST", "MINIMUM", "MAXIMUM", "SUM", "REVERSE", "SORT"}:
                for a in available:
                    instr = Instruction(result_var=var, fn_name=fn, args=[a])
                    prefix.append(instr)
                    _build(prefix, depth - 1)
                    prefix.pop()
            elif fn in {"MAP", "FILTER", "COUNT"}:
                lam_names = ["+1", "-1", "*2", "/2", "*-1", ">0", "<0", "%2==0"]
                for a in available:
                    for lam in lam_names:
                        instr = Instruction(result_var=var, fn_name=fn, args=[a], lambda_name=lam)
                        prefix.append(instr)
                        _build(prefix, depth - 1)
                        prefix.pop()

    _build([], max_length)
    return candidates


def dfs_search(
    input_vars: list[str],
    examples: list[InputOutput],
    max_length: int,
    fn_order: list[str],
) -> SearchStats:
    """
    Depth-first search over programs, trying functions in fn_order (neural
    network guides this ordering).
    """
    stats = SearchStats()

    def _dfs(prefix: list[Instruction], depth: int) -> bool:
        if depth == 0:
            prog = Program(input_vars=input_vars, instructions=list(prefix))
            stats.programs_evaluated += 1
            if _program_consistent(prog, examples):
                stats.found = True
                stats.solution = prog
                return True
            return False

        var = chr(ord("b") + len(prefix))
        available = list(input_vars) + [i.result_var for i in prefix]
        for fn in fn_order:
            if fn in {"HEAD", "LAST", "MINIMUM", "MAXIMUM", "SUM", "REVERSE", "SORT"}:
                for a in available:
                    instr = Instruction(result_var=var, fn_name=fn, args=[a])
                    prefix.append(instr)
                    if _dfs(prefix, depth - 1):
                        return True
                    prefix.pop()
            elif fn in {"MAP", "FILTER", "COUNT"}:
                for a in available:
                    for lam in ["+1", "-1", "*2", "/2", ">0", "<0"]:
                        instr = Instruction(result_var=var, fn_name=fn, args=[a], lambda_name=lam)
                        prefix.append(instr)
                        if _dfs(prefix, depth - 1):
                            return True
                        prefix.pop()
        return False

    _dfs([], max_length)
    return stats


def sort_and_add_search(
    input_vars: list[str],
    examples: list[InputOutput],
    max_length: int,
    ranked_fns: list[tuple[str, float]],
) -> SearchStats:
    """
    Sort-and-Add enumeration (Sect. 4.4): start with the single highest-
    probability function, run DFS; if failed, add the next function, restart.
    Lemma 1 guarantees this greedy order minimises expected runtime under
    the C^T cost model.
    """
    stats = SearchStats()
    active: list[str] = []

    for fn_name, _prob in ranked_fns:
        active.append(fn_name)
        result = dfs_search(input_vars, examples, max_length, active)
        stats.programs_evaluated += result.programs_evaluated
        if result.found:
            stats.found = True
            stats.solution = result.solution
            break

    return stats


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Lemma 1 — why marginal probabilities minimise Sort-and-Add runtime
# ─────────────────────────────────────────────────────────────────────────────

def expected_sort_and_add_runtime(
    fn_marginals: list[float],
    program_length: int,
) -> float:
    """
    Upper-bound on expected Sort-and-Add runtime from Lemma 1.

    Assumption: runtime of DFS search with C active functions is proportional
    to C^T (where T = program_length).  Sort-and-Add adds functions one at a
    time in the given order and restarts DFS after each addition.  The total
    cost is the sum of costs of all rounds until the solution is found.

    Cost of round k (k functions active) = k^T.  The number of rounds needed
    equals the index of the last required function in the ordering.  Lemma 1
    shows this expected cost is minimised by ordering functions in decreasing
    probability, because that is equivalent to minimising a Rank loss.

    Here we compute the expected number of rounds (a monotone transformation
    of the C^T cost) as: E[rounds] = sum_k k * P(k-th function is the last
    needed one) = sum_k P(solution not yet found after k-1 rounds) * k,
    which for independent marginals reduces to sum_k prod_{j<k}(1-p_j) * p_k.
    """
    n = len(fn_marginals)
    total: float = 0.0
    not_yet_found = 1.0
    for k, p in enumerate(fn_marginals, start=1):
        total += not_yet_found * p * k
        not_yet_found *= (1.0 - p)
    # Add cost of exhausting all functions without finding solution.
    total += not_yet_found * (n + 1)
    return total


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Data generation — enumerate programs, filter, produce I/O pairs
# ─────────────────────────────────────────────────────────────────────────────

def generate_io_examples(
    prog: Program,
    n_examples: int = 5,
    max_val: int = 256,
    rng: Optional[random.Random] = None,
) -> list[InputOutput]:
    """
    Generate valid input-output pairs for a program by sampling inputs.
    The paper propagates output-range constraints backward; here we simply
    retry until we collect enough valid examples.
    """
    if rng is None:
        rng = random.Random(0)
    examples: list[InputOutput] = []
    attempts = 0
    while len(examples) < n_examples and attempts < 10_000:
        attempts += 1
        inp: dict[str, Value] = {}
        for v in prog.input_vars:
            # Heuristic: arrays have 3-10 elements; singletons are small ints.
            inp[v] = [rng.randint(-max_val, max_val) for _ in range(rng.randint(3, 8))]
        try:
            out = execute(prog, inp)
            # Discard degenerate outputs (empty lists, etc.).
            if isinstance(out, list) and len(out) == 0:
                continue
            examples.append((inp, out))
        except (IndexError, ValueError, ZeroDivisionError):
            continue
    return examples


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_example_dsl_program_from_paper() -> None:
    """
    Figure 1 program: FILTER(<0) → MAP(*4) → SORT → REVERSE.
    Input [-17,-3,4,11,0,-5,-9,13,6,6,-8,11] → [-12,-20,-32,-36,-68].
    """
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "FILTER", ["a"], lambda_name="<0"),
            Instruction("c", "MAP",    ["b"], lambda_name="*4"),
            Instruction("d", "SORT",   ["c"]),
            Instruction("e", "REVERSE",["d"]),
        ],
    )
    inp: dict[str, Value] = {"a": [-17, -3, 4, 11, 0, -5, -9, 13, 6, 6, -8, 11]}
    result = execute(prog, inp)
    assert result == [-12, -20, -32, -36, -68], f"Got {result}"


def test_example_attribute_vector() -> None:
    """Attribute extraction: Figure 1 program uses FILTER, MAP, SORT, REVERSE."""
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "FILTER",  ["a"], lambda_name="<0"),
            Instruction("c", "MAP",     ["b"], lambda_name="*4"),
            Instruction("d", "SORT",    ["c"]),
            Instruction("e", "REVERSE", ["d"]),
        ],
    )
    attrs = ProgramAttributes.from_program(prog)
    fn_idx = {fn: i for i, fn in enumerate(ALL_FUNCTIONS)}
    assert attrs.vector[fn_idx["FILTER"]]  == 1
    assert attrs.vector[fn_idx["MAP"]]     == 1
    assert attrs.vector[fn_idx["SORT"]]    == 1
    assert attrs.vector[fn_idx["REVERSE"]] == 1
    assert attrs.vector[fn_idx["SUM"]]     == 0
    assert attrs.vector[fn_idx["HEAD"]]    == 0


def test_example_competition_program_0() -> None:
    """
    Appendix A Program 0: sum of the k smallest elements in array b.
    (Buy k paintings at minimum cost.)
    """
    prog = Program(
        input_vars=["k", "b"],
        instructions=[
            Instruction("c", "SORT", ["b"]),
            Instruction("d", "TAKE", ["k", "c"]),
            Instruction("e", "SUM",  ["d"]),
        ],
    )
    inp: dict[str, Value] = {"k": 2, "b": [3, 5, 4, 7, 5]}
    result = execute(prog, inp)
    assert result == 7, f"Got {result}"  # 3 + 4 = 7


def test_example_competition_program_1() -> None:
    """
    Appendix A Program 1: soccer league winner points.
    Points = 3*wins + ties; return maximum.
    """
    prog = Program(
        input_vars=["w", "t"],
        instructions=[
            Instruction("c", "MAP",     ["w"], lambda_name="*3"),
            Instruction("d", "ZIPWITH", ["c", "t"], lambda_name="+"),
            Instruction("e", "MAXIMUM", ["d"]),
        ],
    )
    inp: dict[str, Value] = {"w": [6, 2, 4, 7, 9], "t": [5, 3, 6, 1, 0]}
    result = execute(prog, inp)
    assert result == 27, f"Got {result}"  # 9*3+0 = 27


def test_example_mock_neural_prediction() -> None:
    """
    Neural network ranks functions by descending probability; ground-truth
    functions should appear near the top when noise is low.
    """
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "FILTER",  ["a"], lambda_name="<0"),
            Instruction("c", "MAP",     ["b"], lambda_name="*4"),
            Instruction("d", "SORT",    ["c"]),
            Instruction("e", "REVERSE", ["d"]),
        ],
    )
    attrs = ProgramAttributes.from_program(prog)
    examples = generate_io_examples(prog, n_examples=5)
    pred = mock_neural_predict(examples, attrs, noise=0.05, rng=random.Random(1))
    ranked = pred.ranked()
    top_4_names = {fn for fn, _ in ranked[:4]}
    expected = {"FILTER", "MAP", "SORT", "REVERSE"}
    # With low noise the ground-truth functions should dominate the top slots.
    assert len(top_4_names & expected) >= 3, f"Top 4: {top_4_names}"


def test_example_dfs_search_finds_program() -> None:
    """
    DFS with functions ordered by neural prediction should find the program
    faster than random order (demonstrated by lower programs_evaluated count).
    """
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "SORT",    ["a"]),
            Instruction("c", "REVERSE", ["b"]),
        ],
    )
    examples = generate_io_examples(prog, n_examples=3, max_val=20)
    assert examples, "Need at least one example"

    # Guided order: SORT and REVERSE first.
    guided_order = ["SORT", "REVERSE", "HEAD", "LAST", "SUM", "MINIMUM", "MAXIMUM"]
    stats_guided = dfs_search(["a"], examples, max_length=2, fn_order=guided_order)
    assert stats_guided.found, "Guided DFS should find the program"

    # Adversarial order: SORT and REVERSE last.
    bad_order = ["HEAD", "LAST", "SUM", "MINIMUM", "MAXIMUM", "SORT", "REVERSE"]
    stats_bad = dfs_search(["a"], examples, max_length=2, fn_order=bad_order)
    assert stats_bad.found, "Adversarial DFS should still find it eventually"

    assert stats_guided.programs_evaluated <= stats_bad.programs_evaluated, (
        f"Guided ({stats_guided.programs_evaluated}) should not exceed "
        f"adversarial ({stats_bad.programs_evaluated})"
    )


def test_example_sort_and_add_search() -> None:
    """
    Sort-and-Add: begins with only the highest-probability function; expands
    the active set on failure. Finds the program with fewer evaluations than
    exhaustive search over all functions simultaneously.
    """
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "SORT",    ["a"]),
            Instruction("c", "REVERSE", ["b"]),
        ],
    )
    examples = generate_io_examples(prog, n_examples=3, max_val=15)
    attrs = ProgramAttributes.from_program(prog)

    pred = mock_neural_predict(examples, attrs, noise=0.05, rng=random.Random(7))
    ranked = pred.ranked()

    stats = sort_and_add_search(["a"], examples, max_length=2, ranked_fns=ranked)
    assert stats.found, "Sort-and-Add should find the program"
    assert stats.solution is not None
    assert "SORT" in stats.solution.function_set()
    assert "REVERSE" in stats.solution.function_set()


def test_example_lemma1_optimal_ordering() -> None:
    """
    Lemma 1: ordering functions by decreasing marginal probability minimises
    the Sort-and-Add runtime upper bound.  Verify that the optimal ordering
    gives a lower bound than a shuffled ordering.
    """
    marginals = [0.9, 0.7, 0.3, 0.1, 0.05]
    T = 3

    optimal_cost = expected_sort_and_add_runtime(marginals, T)

    rng = random.Random(99)
    worse_count = 0
    for _ in range(50):
        shuffled = marginals[:]
        rng.shuffle(shuffled)
        cost = expected_sort_and_add_runtime(shuffled, T)
        if cost > optimal_cost:
            worse_count += 1

    # Most random orderings should be worse than the decreasing-probability order.
    assert worse_count >= 30, f"Expected most shuffled orderings to be worse, got {worse_count}/50"


def test_example_io_generation() -> None:
    """Data generation produces M consistent input-output pairs for a program."""
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "MAP", ["a"], lambda_name="*2"),
            Instruction("c", "SUM", ["b"]),
        ],
    )
    examples = generate_io_examples(prog, n_examples=5, max_val=50)
    assert len(examples) == 5
    for inp, out in examples:
        arr = inp["a"]
        assert isinstance(arr, list)
        expected = sum(x * 2 for x in arr)
        assert out == expected, f"Got {out}, expected {expected}"


def test_example_attribute_guides_speedup_hypothesis() -> None:
    """
    Demonstrates the core speedup hypothesis: more-accurate neural predictions
    (lower noise) lead to the correct functions appearing earlier in the ranked
    list, which in turn means Sort-and-Add requires fewer rounds.
    """
    prog = Program(
        input_vars=["a"],
        instructions=[
            Instruction("b", "FILTER", ["a"], lambda_name=">0"),
            Instruction("c", "SUM",    ["b"]),
        ],
    )
    attrs = ProgramAttributes.from_program(prog)
    examples = generate_io_examples(prog, n_examples=5, max_val=100)

    def rounds_to_cover(noise: float) -> int:
        """How many rounds of Sort-and-Add before all true functions are active."""
        pred = mock_neural_predict(examples, attrs, noise=noise, rng=random.Random(42))
        ranked_names = [fn for fn, _ in pred.ranked()]
        true_fns = prog.function_set()
        active: set[str] = set()
        for i, fn in enumerate(ranked_names, start=1):
            active.add(fn)
            if true_fns <= active:
                return i
        return len(ALL_FUNCTIONS)

    rounds_low_noise  = rounds_to_cover(0.05)
    rounds_high_noise = rounds_to_cover(0.45)
    # A more accurate model should require at most as many rounds.
    assert rounds_low_noise <= rounds_high_noise, (
        f"Low-noise rounds ({rounds_low_noise}) > high-noise ({rounds_high_noise})"
    )


# ── Uncovered ──────────────────────────────────────────────────────────────
# - Full encoder architecture: 3-layer sigmoid MLP (K=256) over integer
#   embeddings (E=20), padded to max array length L, averaged over M=5 examples.
# - Actual neural network training with cross-entropy loss on generated corpora
#   of millions of programs (T ∈ {1, …, 4}).
# - SMT-based Sketch integration (Sect. 4.4): encoding DSL semantics as
#   constraint variables and calling the Z3/Sketch solver.
# - λ² integration: deductive pruning combined with Sort-and-Add.
# - RNN encoder / RNN decoder (sequence-to-sequence) ablation (Sect. 5.3).
# - Generalization-across-lengths experiment (Fig. 3b): training on Ttrain < Ttest.
# - Backward constraint propagation for valid input range generation (Sect. 4.2).
# - Equivalence checking for pruning redundant programs during data generation.
# - Appendix G confusion analysis (which functions are hard to discriminate).
