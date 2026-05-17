"""
Rescorla (1988) — "Pavlovian Conditioning: It's Not What You Think It Is"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

import math
from dataclasses import dataclass, field
from typing import Literal


# ── Core terminology ───────────────────────────────────────────────────────────

# Traditional (reflex) view: CS acquires ability to evoke UR via pairing with US.
# Modern (associative) view: organisms learn *relations* among events to represent
# the environment. Three questions structure the paper's critique (abstract / §1):
#   1. What circumstances produce learning?
#   2. What is the content of that learning?
#   3. How does that learning affect performance?

AssociationStrength = float   # paper: associative strength (V); scale [0, 1]

@dataclass
class Stimulus:
    name:       str
    salience:   float = 0.5   # paper: α (Rescorla-Wagner); how readily conditioned


@dataclass
class Association:
    cs:       Stimulus
    us:       Stimulus
    strength: AssociationStrength = 0.0   # paper: V; starts at 0, grows toward λ


# ── Circumstances producing conditioning (§ "Circumstances Producing…") ───────

# Key claim: simple *contiguity* of CS and US is neither necessary nor sufficient.
# What matters is the *information* the CS provides about the US (Rescorla, 1968).

@dataclass
class ContingencyTable:
    """Encodes the statistical relation between a CS and US in an experiment.

    p_us_given_cs    : P(US | CS present)   — shock likelihood during tone
    p_us_given_no_cs : P(US | CS absent)    — base rate of shock without tone

    Paper's Figure 1 & 2: conditioning tracks the *difference* between these two
    probabilities, not merely p_us_given_cs.  When both are equal, conditioning
    fails even though many CS/US contiguities occur.
    """
    p_us_given_cs:    float   # paper: P(US|CS)
    p_us_given_no_cs: float   # paper: P(US|no CS) — the base rate


def contingency(table: ContingencyTable) -> float:
    """ΔP — the informativeness of the CS about the US (Rescorla, 1968 §1).

    Positive:  CS excitatory — signals increased US probability.
    Zero:      CS uninformative — no conditioning despite contiguity (Figure 2).
    Negative:  CS inhibitory — signals reduced US probability (conditioned inhibition).
    """
    return table.p_us_given_cs - table.p_us_given_no_cs


# Two groups sharing the same contiguity but differing in base rate (Figure 1):
_informative_cs   = ContingencyTable(p_us_given_cs=0.5, p_us_given_no_cs=0.0)  # excitatory
_uninformative_cs = ContingencyTable(p_us_given_cs=0.5, p_us_given_no_cs=0.5)  # no learning


# ── Blocking effect (Kamin, 1968 — cited in §"Circumstances…") ────────────────

# Blocking: prior training of stimulus A to signal a US *blocks* later conditioning
# of B when AB compound also signals that US.  Both groups share the same AB/US
# contiguity; they differ in whether A already predicts the US (making B redundant).

@dataclass
class BlockingDesign:
    phase1_pretrained:  Stimulus | None   # paper: A; None = control group lacks pretraining
    compound:           tuple[Stimulus, Stimulus]   # paper: AB compound
    us:                 Stimulus

def blocking_predicts_poor_conditioning(design: BlockingDesign) -> bool:
    """Returns True when blocking is expected — i.e. the target stimulus is redundant.

    Redundancy: if phase1_pretrained already fully predicts the US, the compound
    adds no information, so the novel element receives little conditioning.
    Paper: 'conditioning is not governed by the contiguity that the groups share
    but rather by the informational relation on which they differ' (§Circumstances).
    """
    return design.phase1_pretrained is not None


# ── Conditioned inhibition (§"Circumstances…") ────────────────────────────────

# CS can signal *absence* of a US (negative contingency) — conditioned inhibitor.
# This contradicts the traditional pairing-equals-learning account:
# inhibitory learning occurs with *zero* CS/US contiguities.

InhibitorStrength = float   # paper: V_inhibitor; negative association value

def conditioned_inhibitor_strength(table: ContingencyTable) -> InhibitorStrength:
    """Magnitude of inhibitory association when contingency is negative.

    Paper: 'the organism learns that there is a negative relation between the tone
    and the US … the tone becomes a conditioned inhibitor' (§Circumstances).
    Returns a negative value when contingency is negative; 0 otherwise.
    """
    delta_p = contingency(table)
    return min(delta_p, 0.0)


# ── Rescorla-Wagner model (§"Circumstances…", §"Place of Pavlovian…") ─────────

# Error-correction (delta) rule: associations update proportional to *prediction error*.
# Identical to the delta rule / Widrow-Hoff rule used in connectionist models (§Place).
# Captures why base-rate matters: when context already predicts the US, the CS's
# error signal is smaller, so it acquires less associative strength.

@dataclass
class RescorlaWagnerModel:
    """Rescorla & Wagner (1972): quantitative theory of Pavlovian conditioning.

    λ  : asymptote — maximum conditioning the US supports (paper: λ)
    α  : CS salience / learning rate for the CS (paper: α)
    β  : US learning rate / effectiveness (paper: β)
    """
    lam: float = 1.0   # paper: λ; US asymptote
    alpha: float = 0.5   # paper: α; CS salience
    beta: float = 0.5    # paper: β; US effectiveness

    def update(self, v_sum: float) -> float:
        """ΔV for a single CS on one trial — the prediction-error (surprise) term.

        Paper: 'organisms adjust their Pavlovian associations only when they are
        "surprised"' (§Circumstances).  Learning stops when Σ V_i → λ.

        v_sum : sum of all associative strengths active on this trial (paper: ΣV)
        """
        prediction_error = self.lam - v_sum   # paper: (λ − ΣV)
        return self.alpha * self.beta * prediction_error


# ── Cue-to-consequence selectivity (§"Circumstances…") ────────────────────────

# Garcia & Koelling (1966): not all CS/US pairs are equally associable.
# Internal distress → gustatory CS (taste-aversion learning).
# Peripheral pain   → auditory-visual CS.
# Organisms bring preconceptions — pure empiricism is insufficient.

CueType = Literal["gustatory", "auditory_visual"]
ConsequenceType = Literal["internal_distress", "peripheral_pain"]

NATURAL_ASSOCIABILITY: dict[tuple[CueType, ConsequenceType], float] = {
    # (cue, consequence) → relative ease of conditioning; paper: Garcia & Koelling (1966)
    ("gustatory",      "internal_distress"):  0.9,   # high — natural pairing
    ("auditory_visual","peripheral_pain"):    0.9,   # high — natural pairing
    ("gustatory",      "peripheral_pain"):    0.2,   # low  — cross pairing
    ("auditory_visual","internal_distress"):  0.2,   # low  — cross pairing
}


# ── Content of conditioning: multiple concurrent associations (§"Content…") ───

# The organism learns far more than one CS → US link:
#   - CS ↔ context associations (spatial coding)
#   - within-event associations (object representation)
#   - second-order conditioning (CS2 → CS1 → US chains)

@dataclass
class AssociativeNetwork:
    """Set of all pairwise associations learned during an experiment.

    Paper: 'the organism concurrently forms a broad range of associations among
    a wide variety of stimuli' (§Content).
    """
    associations: list[Association] = field(default_factory=list)

    def add(self, cs: Stimulus, us: Stimulus, strength: float = 0.0) -> None:
        self.associations.append(Association(cs=cs, us=us, strength=strength))

    def strength_of(self, cs_name: str, us_name: str) -> float:
        for assoc in self.associations:
            if assoc.cs.name == cs_name and assoc.us.name == us_name:
                return assoc.strength
        return 0.0


# ── Hierarchical organization (§"Content…", Figures 4-5) ──────────────────────

# Experiment: X signals RH compound; Y signals R and H on *separate* trials.
# After changing value of RH vs. R+H individually, X tracks compound value,
# Y tracks element values.  Conclusion: X formed an association with a *representation
# of RH as a unit*, not two parallel associations to R and H separately.

@dataclass
class CompoundRepresentation:
    """A structured representation of a compound stimulus as a unit.

    Paper: 'hierarchical organization … associations among some pairs of items
    yield new entities that themselves can enter into further associations' (§Content).
    """
    elements: tuple[Stimulus, ...]   # e.g. (R, H) — the compound's components
    value:    float = 0.0            # current reinforcement value of the compound

@dataclass
class HierarchicalAssociation:
    """CS associated with a compound *as a unit* (not element-by-element).

    Paper: X → RH_compound  (hierarchical)
           Y → R, Y → H    (parallel / flat)
    Dissociable by devaluation: responding to X tracks compound value, not element values.
    """
    signal:   Stimulus
    referent: CompoundRepresentation   # the unit the signal points to

def tracks_compound_value(assoc: HierarchicalAssociation, devalued: str) -> bool:
    """True when responding tracks the compound's current value after devaluation.

    Paper (Figure 5 right panel): X tracks RH compound value; Y tracks R and H element
    values.  The distinction proves hierarchical structure was learned for X.

    devalued: which stimulus was extinguished — 'elements' or 'compound'.
    """
    return devalued == "elements"   # X still responds if only elements are devalued


# ── Occasion-setting / facilitation (§"Content…") ─────────────────────────────

# A stimulus can signal a *relation between two other stimuli* rather than a single US.
# The occasion-setter modulates (gates) whether CS → US fires, rather than directly
# evoking a response.  Distinct from excitatory/inhibitory associations.

@dataclass
class OccasionSetter:
    """Stimulus that signals a relation between CS and US (Holland, 1983; Rescorla, 1985).

    Paper: 'associations may play a modulatory, rather than an elicitive, role' (§Content).
    Can have its own independent excitatory or inhibitory associations to elements.
    """
    name:        str
    modulates:   Association   # the CS→US pair it gates
    gate_sign:   Literal["excitatory", "inhibitory"] = "excitatory"

def effective_strength(cs_us: Association, setter: OccasionSetter | None) -> float:
    """Conditioning strength when an occasion-setter is present or absent."""
    base = cs_us.strength
    if setter is None:
        return base
    multiplier = 1.5 if setter.gate_sign == "excitatory" else 0.0
    return base * multiplier


# ── Influences on behavior (§"Influences on Behavior") ────────────────────────

# Three reasons to reject the classical "CS evokes UR" claim:
# 1. Many preparations show CR ≠ UR  (e.g., CS for shock → suppression; US → activity).
# 2. CR form depends on CS *identity*, not just the US.
# 3. Pavlovian signals modulate arbitrary *instrumental* behavior.

ResponseForm = Literal["pecking", "general_activity", "freezing", "burying", "suppression"]

CS_FORM_TABLE: dict[tuple[str, str], ResponseForm] = {
    # (cs_type, us_type) → observed CR form; paper §Influences (Figures 6-7, Pinel & Treit)
    ("localized_keylight", "food"):   "pecking",           # autoshaping in pigeons
    ("diffuse_tone",       "food"):   "general_activity",  # same US, different CS → different CR
    ("diffuse_tone",       "shock"):  "suppression",       # conditioned suppression (Figure 2)
    ("localized_prod",     "shock"):  "burying",           # defensive burying (Pinel & Treit)
}

def conditioned_response_form(cs_type: str, us_type: str) -> ResponseForm | None:
    """Look up the CR form from (CS identity, US identity).

    Paper: 'the form of the conditioned response varies from CS to CS, and so it
    cannot always be like the response to the US' (§Influences, Figure 6).
    """
    return CS_FORM_TABLE.get((cs_type, us_type))


# ── Pavlovian modulation of instrumental behavior (§"Influences", Figure 7) ───

# A Pavlovian CS can selectively enhance the *matching* instrumental response
# (chain-pull for pellet vs. lever-press for sucrose), revealing that associations
# encode specific outcome identity, not just general arousal.

@dataclass
class InstrumentalResponse:
    action:     str        # e.g. "chain_pull", "lever_press"
    reinforcer: str        # e.g. "pellet", "sucrose"
    rate:       float = 1.0   # baseline responses per minute

def pavlovian_modulation(
    instrumental: list[InstrumentalResponse],
    cs_reinforcer: str,
) -> dict[str, float]:
    """Predict selective enhancement of instrumental responses by a Pavlovian CS.

    Paper (Figure 7): CS signaling pellet → enhanced chain-pulling (same reinforcer),
    CS signaling sucrose → enhanced lever-pressing (same reinforcer).
    Modulation is *reinforcer-specific*, not a general energizing effect.
    """
    return {
        r.action: r.rate * (1.5 if r.reinforcer == cs_reinforcer else 1.0)
        for r in instrumental
    }


# ── Connectionism link (§"Place of Pavlovian Conditioning…") ──────────────────

# Rescorla-Wagner delta rule is structurally identical to the Widrow-Hoff delta rule
# used in PDP/connectionist models (McClelland & Rumelhart, 1986).  Both are
# error-correction algorithms that reduce discrepancy between prediction and outcome.

def delta_rule_weight_update(
    weight: float,
    target: float,
    prediction: float,
    learning_rate: float,
) -> float:
    """Widrow-Hoff / Rescorla-Wagner update — paper's explicit bridge to connectionism.

    Paper: 'the so-called delta rule is virtually identical to one popular theory in
    Pavlovian conditioning, the Rescorla-Wagner model.  Both are error-correction
    rules' (§Place).
    """
    return weight + learning_rate * (target - prediction)


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_contingency_not_contiguity() -> None:
    # Replicates the logic of Figure 2: same contiguity, different contingency → different conditioning
    informative   = ContingencyTable(p_us_given_cs=0.4, p_us_given_no_cs=0.0)
    uninformative = ContingencyTable(p_us_given_cs=0.4, p_us_given_no_cs=0.4)
    assert contingency(informative)   > 0.0
    assert contingency(uninformative) == 0.0

def test_example_blocking() -> None:
    # Kamin blocking: pretrained stimulus makes compound element redundant
    tone  = Stimulus("tone")
    light = Stimulus("light")
    shock = Stimulus("shock")
    pretrained = BlockingDesign(phase1_pretrained=light, compound=(light, tone), us=shock)
    control    = BlockingDesign(phase1_pretrained=None,  compound=(light, tone), us=shock)
    assert     blocking_predicts_poor_conditioning(pretrained)
    assert not blocking_predicts_poor_conditioning(control)

def test_example_conditioned_inhibition() -> None:
    # Negative contingency → inhibitor; no CS/US contiguity required
    negative = ContingencyTable(p_us_given_cs=0.0, p_us_given_no_cs=0.5)
    assert conditioned_inhibitor_strength(negative) < 0.0

def test_example_rescorla_wagner_surprise() -> None:
    # Associative strength stops changing when prediction error reaches zero
    model = RescorlaWagnerModel(lam=1.0, alpha=0.5, beta=0.5)
    delta_when_zero_v    = model.update(v_sum=0.0)   # large update at start
    delta_when_full_v    = model.update(v_sum=1.0)   # no update when fully predicted
    assert delta_when_zero_v > 0.0
    assert math.isclose(delta_when_full_v, 0.0)

def test_example_cue_consequence_selectivity() -> None:
    # Garcia & Koelling: gustatory CS pairs better with internal distress
    assert NATURAL_ASSOCIABILITY[("gustatory", "internal_distress")] > \
           NATURAL_ASSOCIABILITY[("gustatory", "peripheral_pain")]

def test_example_hierarchical_association() -> None:
    # X → RH compound (hierarchical); responding tracks compound not element value
    r = Stimulus("red_keylight")
    h = Stimulus("horizontal_stripes")
    rh = CompoundRepresentation(elements=(r, h), value=0.8)
    x  = Stimulus("X")
    assoc = HierarchicalAssociation(signal=x, referent=rh)
    # When elements are devalued (not the compound), X still responds
    assert tracks_compound_value(assoc, devalued="elements")

def test_example_occasion_setting() -> None:
    # Occasion-setter gates CS→US without being directly excitatory
    tone  = Stimulus("tone")
    shock = Stimulus("shock")
    cs_us = Association(cs=tone, us=shock, strength=0.5)
    setter = OccasionSetter(name="light", modulates=cs_us, gate_sign="excitatory")
    assert effective_strength(cs_us, setter) > effective_strength(cs_us, None)

def test_example_cr_form_depends_on_cs() -> None:
    # Same food US → pecking to localized keylight, general activity to diffuse tone
    assert conditioned_response_form("localized_keylight", "food") == "pecking"
    assert conditioned_response_form("diffuse_tone",       "food") == "general_activity"

def test_example_pavlovian_modulates_instrumental() -> None:
    # CS for pellet selectively boosts chain-pull over lever-press (Figure 7)
    chain = InstrumentalResponse(action="chain_pull", reinforcer="pellet", rate=1.0)
    lever = InstrumentalResponse(action="lever_press", reinforcer="sucrose", rate=1.0)
    rates = pavlovian_modulation([chain, lever], cs_reinforcer="pellet")
    assert rates["chain_pull"] > rates["lever_press"]

def test_example_delta_rule_is_rw_model() -> None:
    # Connectionist delta rule and Rescorla-Wagner update are the same computation.
    # RW: ΔV = α·β·(λ − ΣV) = 0.5·0.5·(1.0 − 0.3) = 0.175
    # Delta rule: Δw = η·(target − prediction) = 0.25·(1.0 − 0.3) = 0.175
    # Both produce the same *increment*; delta_rule_weight_update returns new weight.
    rw_delta       = RescorlaWagnerModel(lam=1.0, alpha=0.5, beta=0.5).update(v_sum=0.3)
    new_weight     = delta_rule_weight_update(weight=0.3, target=1.0, prediction=0.3,
                                              learning_rate=0.25)
    dl_delta       = new_weight - 0.3   # extract the increment from the returned weight
    assert math.isclose(rw_delta, dl_delta)


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: autoshaping preparation — behavioral paradigm detail; not a theoretical contribution
# uncovered: second-order conditioning data curves (Figures 3, 5) — figure reproduction; no code insight
# uncovered: within-event associations (Rescorla & Durlach, 1981) — mentioned briefly; no experimental detail given
# uncovered: part-whole perceptual relations experiment (Figure 3 pigeon study) — experimental design; results are illustrative
# uncovered: drug tolerance / immunosuppression applications — applied domains; no computational model presented
# uncovered: two-process (Pavlovian-instrumental) theories (Mowrer, Rescorla & Solomon) — summary mention only; no formalism given
# uncovered: Pearce-Hall and Mackintosh attention models — cited as alternatives to R-W; no detail provided in paper
