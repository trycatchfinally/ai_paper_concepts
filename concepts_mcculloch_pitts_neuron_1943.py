"""
McCulloch and Pitts (1943) — "A Logical Calculus of the Ideas Immanent in Nervous Activity"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Five physical assumptions (§2) ────────────────────────────────────────────
#
# (1) Activity of a neuron is an all-or-none process.
# (2) A fixed number of synapses must fire within the latent-addition period to excite.
# (3) The only significant delay is synaptic delay (one time-step = one synaptic delay).
# (4) An active inhibitory synapse absolutely prevents excitation at that time.
# (5) Net structure does not change with time.

# ── Neuron model ──────────────────────────────────────────────────────────────

@dataclass
class Synapse:
    """
    A directed connection from one neuron to another.
    Paper: synapses are always axon → soma.
    """
    source_id:   int
    target_id:   int
    inhibitory:  bool = False   # paper §1: inhibitory synapse absolutely prevents excitation (assumption 4)
    weight:      int  = 1       # number of excitatory synapses from source to target (paper: n_{ij})


@dataclass
class Neuron:
    """
    McCulloch-Pitts formal neuron.
    Paper: "The activity of the neuron is an all-or-none process" (assumption 1).
    Neuron fires iff the sum of excitatory inputs within the latent-addition period
    meets or exceeds threshold AND no inhibitory synapse is active (assumption 4).
    """
    neuron_id: int
    threshold: int  = 1    # paper: θ_i — minimum excitation required


class Net:
    """
    A net (paper: 𝒩) of McCulloch-Pitts neurons.
    Paper: "The neurons of a given net 𝒩 may be assigned designations c₁, c₂, …"
    Each neuron's state at time t is represented as firing (True) or silent (False).
    Time advances in discrete steps of one synaptic delay.
    """

    def __init__(self, neurons: list[Neuron], synapses: list[Synapse]) -> None:
        self.neurons  = {n.neuron_id: n for n in neurons}
        self.synapses = synapses
        # N_i(t): firing state of neuron i at time t (paper notation: N_i)
        self.state: dict[int, bool] = {n.neuron_id: False for n in neurons}

    # paper: "peripheral afferents" = neurons with no axons synapsing upon them
    def peripheral_afferents(self) -> set[int]:
        targets = {s.target_id for s in self.synapses}
        return {nid for nid in self.neurons if nid not in targets}

    def step(self, external_input: Optional[dict[int, bool]] = None) -> None:
        """
        Advance the net by one synaptic delay (one time step).
        For each non-afferent neuron:
          - Compute excitatory input count (sum of active excitatory synapses).
          - If any inhibitory synapse is active → neuron silent (assumption 4).
          - Else fire iff excitatory input ≥ threshold (assumptions 1, 2).
        """
        new_state: dict[int, bool] = dict(self.state)
        afferents = self.peripheral_afferents()

        # Update afferent neurons from external input
        if external_input:
            for nid, val in external_input.items():
                new_state[nid] = val

        for nid, neuron in self.neurons.items():
            if nid in afferents:
                continue  # driven by external input, not by other neurons
            # Gather incoming synapses
            incoming = [s for s in self.synapses if s.target_id == nid]
            # Assumption 4: any active inhibitory synapse → silence
            inhibited = any(
                s.inhibitory and self.state.get(s.source_id, False)
                for s in incoming
            )
            if inhibited:
                new_state[nid] = False
                continue
            # Sum excitatory weights from active sources
            excitation = sum(
                s.weight
                for s in incoming
                if not s.inhibitory and self.state.get(s.source_id, False)
            )
            new_state[nid] = excitation >= neuron.threshold

        self.state = new_state


# ── Logical operations implemented as nets ────────────────────────────────────
#
# Paper §3 demonstrates that any logical expression satisfying realizability
# conditions can be implemented as a net.  The following are the canonical examples.

def make_and_net() -> Net:
    """
    Two-input AND: neuron c3 fires iff both c1 and c2 fire.
    Threshold = 2, two excitatory synapses, each weight 1.
    Paper: conjunction is realizable with threshold equal to number of inputs.
    """
    c1 = Neuron(1)
    c2 = Neuron(2)
    c3 = Neuron(3, threshold=2)
    return Net(
        neurons  = [c1, c2, c3],
        synapses = [Synapse(1, 3), Synapse(2, 3)],
    )


def make_or_net() -> Net:
    """
    Two-input OR: c3 fires iff c1 or c2 (or both) fire.
    Threshold = 1.
    """
    c1 = Neuron(1)
    c2 = Neuron(2)
    c3 = Neuron(3, threshold=1)
    return Net(
        neurons  = [c1, c2, c3],
        synapses = [Synapse(1, 3), Synapse(2, 3)],
    )


def make_inhibition_net() -> Net:
    """
    NOT-b AND a: c3 fires iff c1 fires and c2 does not.
    c2 → c3 is an inhibitory synapse (assumption 4).
    Paper: inhibition is absolute — one active inhibitory synapse prevents any firing.
    """
    c1 = Neuron(1)
    c2 = Neuron(2)   # inhibitor
    c3 = Neuron(3, threshold=1)
    return Net(
        neurons  = [c1, c2, c3],
        synapses = [Synapse(1, 3, inhibitory=False), Synapse(2, 3, inhibitory=True)],
    )


# ── Cyclic nets and temporal memory ──────────────────────────────────────────

@dataclass
class CyclicNet:
    """
    Paper §3 (Nets with circles): a net is cyclic if it contains a circle
    (chain c_i, c_{i+1}, … with same start and end).
    Cyclic nets can sustain activity indefinitely — they encode temporal relations
    ("reference to time past becomes indefinite").
    The order of 𝒩 is the cardinality of a minimum cyclic set (neurons whose
    removal leaves the net acyclic).
    """
    base_net:    Net
    cyclic_set:  set[int] = field(default_factory=set)  # minimum set of neurons forming cycles

    @property
    def order(self) -> int:
        """paper: 'the order of a net is an index of the complexity of its behaviour'"""
        return len(self.cyclic_set)


def make_delay_loop(loop_length: int = 2) -> Net:
    """
    Minimal cyclic net: a ring of `loop_length` neurons, each exciting the next.
    Once activated, activity circulates indefinitely (paper: temporal memory / recall).
    """
    neurons = [Neuron(i + 1) for i in range(loop_length)]
    synapses = [
        Synapse(i + 1, (i + 1) % loop_length + 1)
        for i in range(loop_length)
    ]
    return Net(neurons=neurons, synapses=synapses)


# ── Realizability ─────────────────────────────────────────────────────────────
#
# Paper Theorem I: every net of order 0 (acyclic) can be solved in terms of
# Temporal Propositional Expressions (TPE).
#
# Paper Theorem II (informal): for any logical expression in propositional logic
# (with temporal operators) there exists a net that realises it.
#
# We represent TPE as strings for documentation purposes only; checking realizability
# in code would require a full logical-calculus interpreter.

TemporalPropositionExpr = str   # paper: TPE — e.g. "N1(t-1) ∧ N2(t-1)"


def acyclic_net_to_tpe(net: Net, neuron_id: int) -> TemporalPropositionExpr:
    """
    Sketch: for an acyclic (order-0) net, the firing condition of any neuron
    can be written as a Boolean combination of afferent actions delayed by
    one synaptic step (paper: Theorem I).
    Returns a human-readable TPE string — not an executable formula.
    """
    incoming = [s for s in net.synapses if s.target_id == neuron_id]
    excitatory = [s for s in incoming if not s.inhibitory]
    inhibitory = [s for s in incoming if s.inhibitory]
    excit_expr = " ∨ ".join(f"N{s.source_id}(t-1)" for s in excitatory) or "⊥"
    inhib_expr = " ∨ ".join(f"N{s.source_id}(t-1)" for s in inhibitory) or "⊤"
    return f"({excit_expr}) ∧ ¬({inhib_expr})"


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_and_gate() -> None:
    # AND: fires only when both inputs active
    net = make_and_net()
    net.step(external_input={1: True, 2: True})
    net.step()
    assert net.state[3] is True

    net2 = make_and_net()
    net2.step(external_input={1: True, 2: False})
    net2.step()
    assert net2.state[3] is False


def test_example_or_gate() -> None:
    # OR: fires when either input active
    net = make_or_net()
    net.step(external_input={1: False, 2: True})
    net.step()
    assert net.state[3] is True


def test_example_inhibition() -> None:
    # inhibition: c1 fires, c2 fires → c3 silent (absolute inhibition, assumption 4)
    net = make_inhibition_net()
    net.step(external_input={1: True, 2: True})
    net.step()
    assert net.state[3] is False

    net2 = make_inhibition_net()
    net2.step(external_input={1: True, 2: False})
    net2.step()
    assert net2.state[3] is True


def test_example_cyclic_net_order() -> None:
    # a delay loop of 2 neurons has cyclic set of size 2 → order 2
    loop = make_delay_loop(2)
    cn = CyclicNet(base_net=loop, cyclic_set={1, 2})
    assert cn.order == 2


def test_example_tpe_sketch() -> None:
    # acyclic net TPE is a string combining source neuron actions
    net = make_and_net()
    tpe = acyclic_net_to_tpe(net, neuron_id=3)
    assert "N1(t-1)" in tpe
    assert "N2(t-1)" in tpe


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: formal TPE grammar and recursive definition (§2) — symbolic logic notation, code adds no insight over the math
# uncovered: Theorem II proof (arbitrary logical expression → realizable net) — existence proof, not algorithmic
# uncovered: extended realizability and the S-functor formalism (Carnap Language II notation) — purely logical; code would be a formula interpreter, not a concepts illustration
# uncovered: facilitation, extinction, and learning (§1 caveats) — paper explicitly defers these; formal equivalence argument is prose, not algorithm
# uncovered: equivalence of nervous-excitation assumptions (different inhibition models) — equivalence proof, covered by paper's narrative
