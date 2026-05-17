"""
Turing (1950) — "Computing Machinery and Intelligence"
Mind 49: 433-460.

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Sequence


# ── §1–2  The Imitation Game ───────────────────────────────────────────────────

class Role(Enum):
    """The three roles in the imitation game (§1)."""
    HUMAN_A    = auto()   # paper: A — man who tries to deceive interrogator
    HUMAN_B    = auto()   # paper: B — woman who tries to help interrogator
    MACHINE    = auto()   # paper: machine taking the place of A in the Turing variant
    INTERROGATOR = auto() # paper: C — tries to identify which is man, which woman/machine


@dataclass
class ImitationGame:
    """
    The 'imitation game' reframes 'Can machines think?' into an empirical question
    about discriminability (§1).  Communication is text-only (teletype) so that
    physical cues (voice, appearance) are ruled out — only intellectual capacity is
    tested (§2).
    """
    interrogator_correct: int = 0   # number of correct identifications by C
    trials: int = 0                 # total rounds played

    def interrogator_advantage(self) -> float:
        """
        The operative question: does substituting a machine for A change how often
        C makes the right identification?  If not, the machine has passed (§1).
        """
        if self.trials == 0:
            return 0.0
        return self.interrogator_correct / self.trials

    # Turing's 1950 conjecture: after 50 years, a machine with ~10^9 bits of storage
    # could fool the average interrogator >30% of the time after 5 min (§6 preamble).
    PREDICTED_STORAGE_BITS: int = 10 ** 9    # paper: "storage capacity of about 10^9"
    PREDICTED_YEAR: int = 2000               # paper: "about fifty years' time"
    PREDICTED_FOOL_RATE: float = 0.30        # paper: interrogator right <70% of the time


# ── §4  Digital Computers — architecture ──────────────────────────────────────

@dataclass
class Store:
    """
    The store holds both data and program (§4).
    Corresponds to the human computer's paper sheets AND his book of rules.
    """
    capacity_digits: int          # packet size varies by machine (§4)
    contents: dict[int, int] = field(default_factory=dict)  # address → value

    def read(self, address: int) -> int:
        return self.contents.get(address, 0)

    def write(self, address: int, value: int) -> None:
        self.contents[address] = value


@dataclass
class Instruction:
    """
    A single packed instruction (§4).
    Turing's example: '6809430217' encodes two addresses and operation code 17
    ('Add the number in position 6809 to that in 4302…').
    """
    op_code: int        # paper: identifies which of the possible operations to perform
    src_addr: int       # paper: first operand address
    dst_addr: int       # paper: second operand address / destination


@dataclass
class DigitalComputer:
    """
    Three-part model of a digital computer (§4):
      (i)   Store      — memory for data and instructions
      (ii)  Executive  — carries out individual operations
      (iii) Control    — sequences instructions; handles conditional jumps
    """
    store: Store
    program: list[Instruction] = field(default_factory=list)
    pc: int = 0   # program counter; paper: instructions normally obeyed in stored order

    def step(self) -> None:
        """Execute one instruction; Control advances pc or jumps (§4)."""
        if self.pc >= len(self.program):
            return
        instr = self.program[self.pc]
        # Executive unit dispatches on op_code; details are machine-specific (§4)
        self._execute(instr)
        self.pc += 1

    def _execute(self, instr: Instruction) -> None:
        # Stub — the paper's point is the architecture, not a specific ISA.
        ...


# ── §4  Digital computer with a random element ────────────────────────────────

@dataclass
class StochasticComputer(DigitalComputer):
    """
    A digital computer with a random element (§4).
    Sometimes described as having 'free will' — Turing rejects that label.
    Behaviourally indistinguishable from a deterministic machine (e.g. one that
    uses digits of π as its 'random' source).
    """
    rng: Callable[[], int] = field(default_factory=lambda: (lambda: 0))
    # paper: 'It is not normally possible to determine from observing a machine
    #         whether it has a random element' (§4)


# ── §5  Discrete-State Machines and Universality ──────────────────────────────

@dataclass
class DiscreteStateMachine:
    """
    Machines that 'move by sudden jumps or clicks from one quite definite state to
    another' (§5).  Digital computers are a subset.  Key property: small errors in
    initial state do NOT amplify — contrasted with Laplace's universe (§5).
    """
    states: frozenset[str]              # paper: Q = {q1, q2, q3, …}
    inputs: frozenset[str]              # paper: input signals i0, i1, …
    outputs: frozenset[str]             # paper: output signals o0, o1, …
    transition: dict[tuple[str, str], str]   # (state, input) → next state
    output_map: dict[str, str]               # state → output signal
    current_state: str = ""

    def tick(self, input_signal: str) -> str:
        """Advance one step; return current output signal (§5)."""
        self.current_state = self.transition[(self.current_state, input_signal)]
        return self.output_map[self.current_state]


# Turing's clicking-wheel example (§5):
#   states  q1, q2, q3  (wheel position)
#   inputs  i0, i1       (lever position)
#   output  o1 only in state q3  (lamp on)
CLICKING_WHEEL = DiscreteStateMachine(
    states=frozenset({"q1", "q2", "q3"}),
    inputs=frozenset({"i0", "i1"}),
    outputs=frozenset({"o0", "o1"}),
    transition={
        ("q1", "i0"): "q2", ("q1", "i1"): "q1",
        ("q2", "i0"): "q3", ("q2", "i1"): "q2",
        ("q3", "i0"): "q1", ("q3", "i1"): "q3",
    },
    output_map={"q1": "o0", "q2": "o0", "q3": "o1"},
    current_state="q1",
)


@dataclass
class UniversalMachine:
    """
    A digital computer that can mimic any discrete-state machine by simulating its
    transition table (§5).  This is what Turing means by 'universal machine.'
    Consequence: 'all digital computers are in a sense equivalent' (§5).
    The imitation game with the mimicking machine as A and the target machine as B
    would be indistinguishable to the interrogator (§5).
    """
    # paper: 'it must be programmed afresh for each new machine which it is desired to mimic'
    simulated_machine: DiscreteStateMachine | None = None

    def load(self, machine: DiscreteStateMachine) -> None:
        """Re-program for a new target — no new hardware required (§5)."""
        self.simulated_machine = machine

    def tick(self, input_signal: str) -> str:
        if self.simulated_machine is None:
            raise RuntimeError("no machine loaded")
        return self.simulated_machine.tick(input_signal)


# ── §6  Nine Objections (catalogue) ──────────────────────────────────────────

class Objection(Enum):
    """
    The nine contrary views Turing catalogs and rebuts in §6.
    Each carries a short summary of his counter-argument.
    """
    THEOLOGICAL        = 1   # God gave souls only to humans; Turing: restricts God's freedom
    HEADS_IN_SAND      = 2   # consequences too dreadful; Turing: consolation, not argument
    MATHEMATICAL       = 3   # Gödel/halting incompleteness; Turing: same limits apply to humans
    CONSCIOUSNESS      = 4   # Jefferson: machine must feel; Turing: leads to solipsism
    DISABILITIES       = 5   # machines can't be kind/creative/etc.; Turing: storage capacity
    LOVELACE           = 6   # 'originates nothing'; Turing: universality + learning
    CONTINUITY_NS      = 7   # nervous system is continuous; Turing: discrete can approximate
    INFORMALITY        = 8   # no complete rules of conduct; Turing: undistributed middle
    ESP                = 9   # telepathy undermines the test; Turing: use telepathy-proof room


@dataclass
class MathematicalObjectionAnalysis:
    """
    The mathematical objection (§6.3) is the most technically grounded.
    Gödel (1931) and Turing (1937) show every sufficiently powerful formal system
    has statements it cannot decide.  Turing's halting-problem result applies
    directly to discrete-state machines.
    Turing's rebuttal: the same undecidability applies to human reasoners; the
    claim of human exemption is asserted, not proved.
    """
    # paper: 'there are certain things that such a machine cannot do'
    undecidable_question_template: str = (
        "Consider the machine specified as follows: {description}. "
        "Will this machine ever answer 'Yes' to any question?"
    )
    # paper: 'it has only been stated, without any sort of proof, that no such
    #         limitations apply to the human intellect'
    human_exemption_proved: bool = False


@dataclass
class LovelaceObjectionAnalysis:
    """
    Lady Lovelace's objection (§6.6): 'The Analytical Engine has no pretensions
    to originate anything. It can do whatever we know how to order it to perform.'
    Turing's rebuttal: universality means the Analytical Engine could have simulated
    any discrete-state machine, including learning ones; Lovelace lacked evidence,
    not proof of impossibility.
    Turing also notes that machines frequently surprise him — the 'no surprises'
    variant of the objection rests on a logical fallacy (simultaneous implication).
    """
    lovelace_quote: str = (
        "The Analytical Engine has no pretensions to originate anything. "
        "It can do whatever we know how to order it to perform."
    )
    # paper: 'Machines take me by surprise with great frequency' (§6.6)
    turing_surprises_machines: bool = True
    # Fallacy: assuming that knowing a fact implies knowing all its consequences (§6.6)
    simultaneous_implication_fallacy: bool = True


# ── §6  Errors of functioning vs. errors of conclusion ───────────────────────

class ErrorKind(Enum):
    """
    Two distinct types of machine error, needed to rebut the 'machines can't make
    mistakes' disability objection (§6.5).
    """
    FUNCTIONING  = auto()   # hardware/electrical fault; abstract machines are free of these
    CONCLUSION   = auto()   # machine outputs a false proposition; clearly possible


# ── §7  Learning Machines ──────────────────────────────────────────────────────

class PropositionStatus(Enum):
    """
    Status labels for propositions in a child machine's belief store (§7).
    Turing sketches a knowledge-representation scheme well before the term existed.
    """
    WELL_ESTABLISHED  = auto()   # triggers action if also imperative
    CONJECTURE        = auto()
    PROVED_THEOREM    = auto()
    AUTHORITY         = auto()   # 'given by authority' — teacher says so
    IMPERATIVE        = auto()   # causes action when classified as well-established


@dataclass
class Proposition:
    """A belief held by the child machine with a mutable status (§7)."""
    content: str
    status: PropositionStatus


@dataclass
class ChildMachine:
    """
    The child-machine proposal (§7): instead of programming an adult mind, start with
    a near-blank slate ('a notebook as one buys it from the stationer's') and subject
    it to education.
    Analogy to evolution (§7):
        child machine structure  ↔ hereditary material
        machine changes          ↔ mutation
        experimenter's judgment  ↔ natural selection
    Advantages over evolution: experimenter is not restricted to random mutations and
    can target known weaknesses directly.
    """
    beliefs: list[Proposition] = field(default_factory=list)
    # paper: 'Rather little mechanism, and lots of blank sheets' (§7)
    initial_mechanism_size: str = "minimal"

    def reinforce(self, proposition: Proposition, reward: bool) -> None:
        """
        Reward/punishment learning (§7): events preceding punishment become less
        likely; events preceding reward become more likely.
        Does not presuppose feelings on the part of the machine.
        """
        ...  # stub — behavioural update logic is not the paper's main contribution

    def promote_to_well_established(self, content: str) -> None:
        """
        When an imperative proposition achieves WELL_ESTABLISHED status, the machine
        automatically executes the corresponding action (§7).
        Example: 'Do your homework now' moves from conjecture to action trigger.
        """
        for prop in self.beliefs:
            if prop.content == content and prop.status == PropositionStatus.IMPERATIVE:
                prop.status = PropositionStatus.WELL_ESTABLISHED


@dataclass
class LearningMachineParadoxResolution:
    """
    The 'learning machine paradox' (§7): how can a machine's rules change if the
    rules fully determine its behaviour?
    Resolution: the time-invariant meta-rules determine how ephemeral sub-rules
    (the learned content) are updated.  Analogy to the US Constitution (§7).
    """
    meta_rules_time_invariant: bool = True    # the machine specification never changes
    learned_rules_ephemeral: bool = True      # only claim validity until revised
    # paper: 'the rules which get changed in the learning process are of a rather
    #         less pretentious kind, claiming only an ephemeral validity'


@dataclass
class RandomElementInSearch:
    """
    Turing argues for including a random element in learning machines to aid search (§7).
    Random search avoids maintaining an explicit frontier; multiple solutions means
    revisiting a candidate is only a minor inefficiency.
    Analogy: evolution uses random mutation because systematic search over genetic
    combinations is computationally intractable (§7).
    """
    # Example problem from §7: find n in [50, 200] where n == (sum of digits of n)^2
    search_range: tuple[int, int] = (50, 200)
    systematic_search_disadvantage: str = "large gaps without solutions must be traversed in order"
    random_search_disadvantage: str = "may revisit candidates; acceptable when solutions are dense"


# ── §5 / §7  Storage capacity as the master variable ─────────────────────────

@dataclass
class StorageCapacityEstimates:
    """
    Storage capacity appears as the key quantitative variable throughout the paper (§5, §7).
    Turing gives concrete figures for the Manchester machine and for the brain.
    """
    # paper: 'the number for the machine now working at Manchester is about 2^165,000'
    manchester_machine_bits: int = 165_000       # log2 of state count (§5)
    # paper: 'Estimates of the storage capacity of the brain vary from 10^10 to 10^15'
    brain_lower_estimate_bits: int = 10 ** 10
    brain_upper_estimate_bits: int = 10 ** 15
    # paper: Turing inclines to the lower value, believes 10^9 sufficient for the game
    imitation_game_threshold_bits: int = 10 ** 9
    # paper: 'The capacity of the Encyclopaedia Britannica, 11th edition, is 2 × 10^9'
    encyclopaedia_britannica_bits: int = 2 * 10 ** 9


# ── §6 (preamble)  Supercritical-mind analogy ─────────────────────────────────

class CriticalityClass(Enum):
    """
    The atomic-pile analogy for minds (§7 preamble):
    subcritical — ideas die out (most minds, all animals)
    supercritical — a single injected idea triggers a cascade of new ideas
    """
    SUBCRITICAL   = auto()   # average idea spawns < 1 response idea
    SUPERCRITICAL = auto()   # injected idea produces 'secondary, tertiary and more remote ideas'


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_imitation_game_metric() -> None:
    # Illustrates the operational definition: a proportion, not a yes/no verdict
    game = ImitationGame(interrogator_correct=65, trials=100)
    assert 0.0 <= game.interrogator_advantage() <= 1.0
    # Turing's conjecture: after 50 years interrogator right < 70%
    assert ImitationGame.PREDICTED_FOOL_RATE == 0.30


def test_example_discrete_state_machine_tick() -> None:
    # The clicking-wheel from §5: verify state q3 produces output o1
    dsm = DiscreteStateMachine(
        states=frozenset({"q1", "q2", "q3"}),
        inputs=frozenset({"i0", "i1"}),
        outputs=frozenset({"o0", "o1"}),
        transition={
            ("q1", "i0"): "q2", ("q1", "i1"): "q1",
            ("q2", "i0"): "q3", ("q2", "i1"): "q2",
            ("q3", "i0"): "q1", ("q3", "i1"): "q3",
        },
        output_map={"q1": "o0", "q2": "o0", "q3": "o1"},
        current_state="q1",
    )
    dsm.tick("i0")  # q1 → q2
    dsm.tick("i0")  # q2 → q3
    out = dsm.tick("i1")  # q3 stays q3; lamp on
    assert out == "o1"


def test_example_universal_machine_load() -> None:
    # Universality: load any DSM without changing hardware
    um = UniversalMachine()
    um.load(CLICKING_WHEEL)
    assert um.simulated_machine is not None


def test_example_objection_catalogue() -> None:
    # All nine objections are named
    assert len(Objection) == 9
    assert Objection.MATHEMATICAL.value == 3
    assert Objection.ESP.value == 9


def test_example_error_kinds() -> None:
    # Abstract machines have no functioning errors; conclusion errors are always possible
    # Two distinct kinds — verify both exist and are different enum members
    assert ErrorKind.FUNCTIONING.value != ErrorKind.CONCLUSION.value


def test_example_proposition_promotion() -> None:
    # When teacher says something and 'everything teacher says is true', the imperative fires
    cm = ChildMachine(beliefs=[
        Proposition("Do your homework now", PropositionStatus.IMPERATIVE),
    ])
    cm.promote_to_well_established("Do your homework now")
    assert cm.beliefs[0].status == PropositionStatus.WELL_ESTABLISHED


def test_example_storage_capacity_ordering() -> None:
    # Verify the quantitative hierarchy Turing sketches in §5 and §7
    est = StorageCapacityEstimates()
    assert est.manchester_machine_bits < est.imitation_game_threshold_bits
    assert est.imitation_game_threshold_bits <= est.encyclopaedia_britannica_bits


def test_example_learning_machine_paradox() -> None:
    # Meta-rules are fixed; learned rules are ephemeral — no real paradox
    res = LearningMachineParadoxResolution()
    assert res.meta_rules_time_invariant
    assert res.learned_rules_ephemeral


def test_example_objections_have_unique_values() -> None:
    # Sanity check: enum values form a contiguous range 1–9
    values: Sequence[int] = [o.value for o in Objection]
    assert sorted(values) == list(range(1, 10))


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: §3 machine scope restriction — argument for limiting to digital computers
#            is discursive; code adds no insight over the prose
# uncovered: §6.7 differential-analyser approximation — the statistical argument that
#            a DSM can approximate a continuous machine with random rounding is a
#            probabilistic prose argument, not a data structure
# uncovered: §6.8 informality of behaviour / undistributed-middle fallacy — purely
#            logical/philosophical; no data structure captures the argument usefully
# uncovered: §6.9 ESP / telepathy-proof room — the argument and its counter are
#            thought experiments; modelling ESP would be satirical rather than illuminating
# uncovered: §7 skin-of-an-onion analogy — rhetorical device, not a formal model
# uncovered: §7 evolution speed-up by directed mutation — prose conjecture; the
#            RandomElementInSearch dataclass captures the related search argument
# uncovered: full simulation of the imitation game interaction — the paper's point is
#            the criterion, not the mechanics of running a session
