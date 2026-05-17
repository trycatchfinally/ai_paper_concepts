"""
Ryan & Deci (2000) — "Self-Determination Theory and the Facilitation of Intrinsic
Motivation, Social Development, and Well-Being"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple

import numpy as np


# ── Basic Psychological Needs ──────────────────────────────────────────────────

class Need(Enum):
    """The three innate psychological needs posited by SDT (Abstract; §"Psychological Needs").

    These are treated as essential nutrients: deprivation of any one impairs
    well-being even when the other two are satisfied. (§"Psychological Needs and Mental Health")
    """
    COMPETENCE  = auto()   # effectance, mastery, feeling capable — from White (1963), Harter (1978)
    AUTONOMY    = auto()   # volition, self-authorship, internal perceived locus of causality (ILOC)
    RELATEDNESS = auto()   # belonging, connectedness with significant others


@dataclass
class NeedSatisfaction:
    """Snapshot of need satisfaction levels for a person in a context.

    Satisfaction → well-being; thwarting → ill-being.  (§"Psychological Needs and Mental Health")
    Scale is intentionally unbounded; negative values represent thwarting.
    """
    competence:  float  # paper: "feelings of competence" (CET sub-theory)
    autonomy:    float  # paper: "sense of autonomy / ILOC" (CET sub-theory)
    relatedness: float  # paper: "secure relational base" (§Intrinsic Motivation)

    def is_thwarted(self, need: Need) -> bool:
        """Returns True when a need is actively blocked (negative satisfaction)."""
        return bool(getattr(self, need.name.lower()) < 0)

    def well_being_index(self) -> float:
        """Composite index — all three must be positive for full eudaimonia.

        Paper: "individuals cannot thrive without satisfying all of them, any more than
        people can thrive with water but not food." (§"Psychological Needs and Mental Health")
        """
        return float(np.mean([self.competence, self.autonomy, self.relatedness]))


# ── Perceived Locus of Causality ───────────────────────────────────────────────

class PerceivedLocusOfCausality(Enum):
    """deCharms (1968) construct central to CET; also called PLOC.

    Determines whether an action is experienced as self-initiated or coerced.
    CET: competence gains intrinsic-motivation credit only when accompanied by ILOC.
    (§Intrinsic Motivation; §"Cognitive Evaluation Theory")
    """
    IMPERSONAL = auto()   # amotivation: no sense of agency at all
    EXTERNAL   = auto()   # action originates outside the self
    SOMEWHAT_EXTERNAL = auto()  # introjected: partially taken in but ego-pressured
    SOMEWHAT_INTERNAL = auto()  # identified: consciously owned
    INTERNAL   = auto()   # integrated or intrinsic: fully self-authored


# ── Motivation Taxonomy (OIT continuum) ────────────────────────────────────────

class RegulatoryStyle(Enum):
    """Organismic Integration Theory (OIT) taxonomy — Figure 1 in the paper.

    Ordered left-to-right on the self-determination continuum.
    """
    AMOTIVATION  = 0   # no intent; nonvaluing or incompetence
    EXTERNAL     = 1   # compliance; external rewards/punishments
    INTROJECTED  = 2   # ego-involved; internal rewards/punishments; contingent self-esteem
    IDENTIFIED   = 3   # conscious valuing; personal importance
    INTEGRATED   = 4   # congruent with self; fully assimilated values
    INTRINSIC    = 5   # inherent satisfaction; enjoyment; interest


@dataclass
class MotivationalState:
    """A person's motivation for a specific behavior at a given moment.

    Paper: "SDT has been able to identify several distinct types of motivation,
    each of which has specifiable consequences for learning, performance, personal
    experience, and well-being." (§"The Nature of Motivation")
    """
    style: RegulatoryStyle
    ploc:  PerceivedLocusOfCausality

    @property
    def is_self_determined(self) -> bool:
        """True for IDENTIFIED, INTEGRATED, INTRINSIC styles (autonomous motivation composite)."""
        return self.style.value >= RegulatoryStyle.IDENTIFIED.value

    @property
    def is_controlled(self) -> bool:
        """EXTERNAL + INTROJECTED form the "controlled motivation composite" (§Self-Regulation)."""
        return self.style in (RegulatoryStyle.EXTERNAL, RegulatoryStyle.INTROJECTED)


# ── Cognitive Evaluation Theory (CET) ─────────────────────────────────────────

@dataclass
class CETEvent:
    """A social-contextual event processed through the CET lens.

    CET (sub-theory of SDT) specifies how environmental events affect intrinsic
    motivation via their impact on perceived competence and autonomy.
    (§"Cognitive Evaluation Theory"; Deci & Ryan, 1985)
    """
    description: str
    competence_impact: float   # positive = effectance-promoting; negative = demeaning
    autonomy_impact:   float   # positive = choice/self-direction; negative = controlling

    def intrinsic_motivation_delta(self) -> float:
        """Both competence and autonomy must be supported to enhance intrinsic motivation.

        Paper: "feelings of competence will not enhance intrinsic motivation unless
        accompanied by a sense of autonomy." (§Intrinsic Motivation)
        Modeled as a product: one zero factor collapses the gain.
        """
        return self.competence_impact * self.autonomy_impact


# Common CET event prototypes (§Intrinsic Motivation)
OPTIMAL_CHALLENGE       = CETEvent("optimal challenge",             competence_impact=+1.0, autonomy_impact=+0.5)
POSITIVE_FEEDBACK       = CETEvent("positive performance feedback", competence_impact=+1.0, autonomy_impact=+1.0)
NEGATIVE_FEEDBACK       = CETEvent("negative performance feedback", competence_impact=-1.0, autonomy_impact=+0.0)
TANGIBLE_REWARD         = CETEvent("contingent tangible reward",    competence_impact=+0.5, autonomy_impact=-1.0)
# Deci, Koestner & Ryan (1999) meta-analysis: all expected tangible rewards undermine IM
THREAT_OR_DEADLINE      = CETEvent("threat or deadline",            competence_impact=+0.0, autonomy_impact=-1.0)
CHOICE_AND_DIRECTION    = CETEvent("choice and self-direction",     competence_impact=+0.5, autonomy_impact=+1.0)


# ── Internalization Process (OIT) ──────────────────────────────────────────────

class InternalizationOutcome(NamedTuple):
    """Result of attempting to internalize an extrinsically motivated regulation.

    OIT: internalization + integration transform external regulation into autonomous
    self-regulation.  (§"Self-Regulation of Extrinsic Motivation")
    """
    reached_style:  RegulatoryStyle
    integrated:     bool    # True only when regulation is fully assimilated to the self


def internalize(
    initial_style: RegulatoryStyle,
    relatedness_support: float,    # [0, 1]; low → stays external/introjected
    competence_support:  float,    # [0, 1]; must feel efficacious to adopt
    autonomy_support:    float,    # [0, 1]; required for integration (not just identification)
) -> InternalizationOutcome:
    """Model the regulatory style that results from a given social context.

    OIT proposition:
    - Relatedness support is necessary for any internalization to occur
      (person must feel cared for by the group endorsing the behavior).
    - Competence support enables identification (conscious valuing).
    - Autonomy support is the critical ingredient for integration.
      (§"Facilitating Integration of Extrinsic Motivation"; Deci et al., 1994)

    This is a simplified ordinal model; actual SDT prediction is continuous.
    """
    if relatedness_support < 0.3:
        # Without a felt connection to relevant others, behavior stays amotivated or external
        return InternalizationOutcome(reached_style=RegulatoryStyle.EXTERNAL, integrated=False)

    if competence_support < 0.3:
        # Cannot adopt a regulation for activities one feels incompetent to perform
        return InternalizationOutcome(reached_style=RegulatoryStyle.INTROJECTED, integrated=False)

    if autonomy_support < 0.5:
        # Controlling contexts yield at most introjection (ego-involvement), not identification
        return InternalizationOutcome(reached_style=RegulatoryStyle.INTROJECTED, integrated=False)

    if autonomy_support >= 0.8:
        # Full autonomy support → deep "holistic processing" (Kuhl & Fuhrmann, 1998) → integration
        return InternalizationOutcome(reached_style=RegulatoryStyle.INTEGRATED, integrated=True)

    # Moderate autonomy support: conscious valuing but not full self-synthesis
    return InternalizationOutcome(reached_style=RegulatoryStyle.IDENTIFIED, integrated=False)


# ── Social Context Classifier ──────────────────────────────────────────────────

@dataclass
class SocialContext:
    """An interpersonal or institutional environment.

    SDT examines how contexts catalyze or undermine the three basic needs.
    (§"Self-Determination Theory"; §Conclusions)
    """
    label: str
    provides_autonomy_support: bool    # vs. controlling: directives, surveillance, pressured eval
    provides_competence_support: bool  # vs. excessive negative feedback, tasks below/above skill
    provides_relatedness_support: bool # vs. cold, ignoring, dismissive behavior

    def needs_supported(self) -> list[Need]:
        supported = []
        if self.provides_autonomy_support:    supported.append(Need.AUTONOMY)
        if self.provides_competence_support:  supported.append(Need.COMPETENCE)
        if self.provides_relatedness_support: supported.append(Need.RELATEDNESS)
        return supported

    def predicts_intrinsic_motivation(self) -> bool:
        """CET requires autonomy + competence support; relatedness distal but helpful.

        Paper: "autonomy and competence supports are highly salient for producing
        variability in intrinsic motivation." (§Intrinsic Motivation)
        """
        return self.provides_autonomy_support and self.provides_competence_support


# ── Aspiration Content: Intrinsic vs. Extrinsic Goals ─────────────────────────

class AspirationType(Enum):
    """Kasser & Ryan (1993, 1996) taxonomy of life goals relative to need satisfaction.

    Intrinsic aspirations → direct need fulfillment → well-being
    Extrinsic aspirations → indirect/no fulfillment → hedonic plateau or ill-being
    (§"Psychological Needs and Mental Health")
    """
    INTRINSIC = auto()  # affiliation, personal growth, community contribution
    EXTRINSIC = auto()  # wealth, fame, image — "American dream" goals


@dataclass
class LifeGoal:
    label: str
    aspiration_type: AspirationType

    def predicts_well_being_on_attainment(self) -> bool:
        """Paper: attainment of intrinsic aspirations → well-being; extrinsic → not.

        Sheldon & Kasser (1998) longitudinal: intrinsic goal success improved well-being;
        extrinsic goal success provided little benefit. (§"Psychological Needs and Mental Health")
        """
        return self.aspiration_type == AspirationType.INTRINSIC


# ── Autonomy ≠ Independence ────────────────────────────────────────────────────

@dataclass
class AutonomyClarification:
    """Conceptual guard against the individualism conflation.

    Paper: "within SDT, autonomy refers not to being independent, detached, or selfish
    but rather to the feeling of volition that can accompany any act, whether dependent
    or independent, collectivist or individualist." (§"Facilitating Integration")

    Kim, Butzel & Ryan (1998): positive relation between autonomy and collectivistic
    attitudes — contradicts the independence-equals-autonomy assumption.
    """
    misconception: str = "autonomy = independence / individualism"
    sdt_definition: str = (
        "autonomy = felt volition; self-endorsement of action; "
        "compatible with dependence, relatedness, and collectivism"
    )


# ── Well-Being Model ───────────────────────────────────────────────────────────

@dataclass
class WellBeingProfile:
    """Daily within-person model of need satisfaction → well-being fluctuations.

    Sheldon, Reis & Ryan (1996) HLM study: daily autonomy + competence satisfaction
    predicted within-person fluctuations in mood, vitality, symptoms, self-esteem.
    Reis et al. (in press): all three needs independently predict daily well-being.
    (§"Psychological Needs and Mental Health")
    """
    day_records: list[NeedSatisfaction] = field(default_factory=list)

    def daily_well_being(self) -> list[float]:
        return [r.well_being_index() for r in self.day_records]

    def variance_explained_by_needs(self) -> float:
        """Placeholder — actual value requires regression against outcome measures."""
        wbs = self.daily_well_being()
        if len(wbs) < 2:
            return 0.0
        return float(np.var(wbs))   # proxy: within-person variance in need satisfaction


# ── Examples ───────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_cet_reward_undermining() -> None:
    # Illustrates the undermining effect: a tangible reward boosts perceived competence
    # but collapses autonomy, producing a net negative on intrinsic motivation.
    # Replicates Deci (1975) and the Deci, Koestner & Ryan (1999) meta-analysis finding.
    delta = TANGIBLE_REWARD.intrinsic_motivation_delta()
    assert delta < 0, "expected reward to undermine IM via ELOC shift"

    # Choice and self-direction: both competence and autonomy positive → gain
    positive_delta = CHOICE_AND_DIRECTION.intrinsic_motivation_delta()
    assert positive_delta > 0


def test_example_internalization_continuum() -> None:
    # Controlling classroom (low autonomy, moderate competence, some relatedness):
    # OIT predicts introjection at best — ego-involvement, not identification.
    outcome = internalize(
        initial_style=RegulatoryStyle.EXTERNAL,
        relatedness_support=0.6,
        competence_support=0.7,
        autonomy_support=0.2,   # teacher is controlling
    )
    assert outcome.reached_style == RegulatoryStyle.INTROJECTED
    assert not outcome.integrated

    # Autonomy-supportive medical training (Williams & Deci, 1996):
    # high on all three supports → integrated regulation
    outcome2 = internalize(
        initial_style=RegulatoryStyle.EXTERNAL,
        relatedness_support=0.8,
        competence_support=0.8,
        autonomy_support=0.9,
    )
    assert outcome2.reached_style == RegulatoryStyle.INTEGRATED
    assert outcome2.integrated


def test_example_need_satisfaction_well_being() -> None:
    # All three needs met → high index
    full = NeedSatisfaction(competence=2.0, autonomy=2.0, relatedness=2.0)
    assert full.well_being_index() > 0

    # Competence met, relatedness thwarted → impoverished well-being
    # Paper: "a social environment that affords competence but fails to nurture
    # relatedness is expected to result in some impoverishment of well-being."
    partial = NeedSatisfaction(competence=2.0, autonomy=2.0, relatedness=-1.0)
    assert partial.well_being_index() < full.well_being_index()
    assert partial.is_thwarted(Need.RELATEDNESS)


def test_example_aspiration_type_predicts_well_being() -> None:
    # Intrinsic goal (personal growth) → well-being on attainment
    growth = LifeGoal("personal growth", AspirationType.INTRINSIC)
    assert growth.predicts_well_being_on_attainment()

    # Extrinsic goal (wealth) → no well-being benefit even when attained
    # Kasser & Ryan (1993): emphasis on financial success negatively associated
    # with well-being indicators including self-esteem and vitality.
    wealth = LifeGoal("financial wealth", AspirationType.EXTRINSIC)
    assert not wealth.predicts_well_being_on_attainment()


def test_example_social_context_predicts_im() -> None:
    # Autonomy-supportive classroom (Deci, Nezlek & Sheinman, 1981)
    classroom_a = SocialContext(
        label="autonomy-supportive teacher",
        provides_autonomy_support=True,
        provides_competence_support=True,
        provides_relatedness_support=True,
    )
    assert classroom_a.predicts_intrinsic_motivation()
    assert len(classroom_a.needs_supported()) == 3

    # Controlling classroom
    classroom_c = SocialContext(
        label="controlling teacher",
        provides_autonomy_support=False,
        provides_competence_support=True,
        provides_relatedness_support=False,
    )
    assert not classroom_c.predicts_intrinsic_motivation()


def test_example_autonomy_not_independence() -> None:
    # Clarifies the key conceptual distinction; not a numeric computation.
    clarification = AutonomyClarification()
    assert "independence" in clarification.misconception
    assert "volition" in clarification.sdt_definition
    assert "collectivism" in clarification.sdt_definition


def test_example_daily_well_being_variance() -> None:
    # Within-person fluctuation model (Sheldon, Reis & Ryan, 1996; Reis et al., in press)
    # Days with high need satisfaction → higher well-being
    profile = WellBeingProfile(day_records=[
        NeedSatisfaction(competence=2.0, autonomy=2.0, relatedness=2.0),  # good day
        NeedSatisfaction(competence=0.5, autonomy=-0.5, relatedness=0.5), # controlled/thwarted
        NeedSatisfaction(competence=1.5, autonomy=1.5, relatedness=1.0),  # moderate day
    ])
    wbs = profile.daily_well_being()
    assert wbs[0] > wbs[1], "high-need day should outscore thwarted day"
    assert profile.variance_explained_by_needs() > 0


def test_example_oit_continuum_ordering() -> None:
    # Validates ordinal structure of the self-determination continuum (Figure 1)
    styles = [
        RegulatoryStyle.AMOTIVATION,
        RegulatoryStyle.EXTERNAL,
        RegulatoryStyle.INTROJECTED,
        RegulatoryStyle.IDENTIFIED,
        RegulatoryStyle.INTEGRATED,
        RegulatoryStyle.INTRINSIC,
    ]
    for i in range(len(styles) - 1):
        assert styles[i].value < styles[i + 1].value

    # Autonomous vs. controlled composite classification
    ext = MotivationalState(RegulatoryStyle.EXTERNAL, PerceivedLocusOfCausality.EXTERNAL)
    assert ext.is_controlled
    assert not ext.is_self_determined

    integ = MotivationalState(RegulatoryStyle.INTEGRATED, PerceivedLocusOfCausality.INTERNAL)
    assert integ.is_self_determined
    assert not integ.is_controlled


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: quasi-simplex correlation structure — Ryan & Connell (1989) empirical
#   evidence that regulatory styles lie on a single continuum; proving simplex
#   patterns requires SEM / LISREL, not typed Python.
# uncovered: hierarchical linear modeling (HLM) — Sheldon, Reis & Ryan (1996) used
#   HLM to partition within- vs. between-person variance; statistical machinery adds
#   no conceptual insight beyond what WellBeingProfile sketches.
# uncovered: CET experimental manipulation details — specific operationalizations
#   (free-choice paradigm, Likert intrinsic-motivation scales) are methodology, not
#   the theory's contribution.
# uncovered: cross-cultural replication — Ryan, Chirkov et al. (1999) Russia study;
#   the finding is "intrinsic aspirations predict well-being universally," already
#   captured by AspirationType; no additional model structure needed.
# uncovered: psychopathology / developmental trajectory modeling — SDT's account of
#   alienation, cold parenting → materialism (Kasser et al., 1995); causal chain
#   involves longitudinal developmental data, not code-expressible structure.
