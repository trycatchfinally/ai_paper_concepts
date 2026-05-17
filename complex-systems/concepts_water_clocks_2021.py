"""
Hwang, Yan, Lin (2021) — "Historical development of water-powered mechanical clocks"
Mechanical Sciences 12, 203–219. https://doi.org/10.5194/ms-12-203-2021

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

# ── §2 Clepsydra typology ─────────────────────────────────────────────────────

class ClepsydraType(Enum):
    OUTFLOW           = auto()  # paper: "outflowing type" — vessel drains; earliest form (Babylon, Egypt ~1400 BCE)
    SIMPLE_INFLOW     = auto()  # paper: "simple inflowing type" — vessel fills; stabilises read rate
    SINKING_BOWL      = auto()  # paper: "sinking bowl type" — perforated bowl sinks; 400 BCE India (§2)
    POLYVASCULAR      = auto()  # paper: "polyvascular type" — cascade of vessels; ancient China (§2)
    OVERFLOW_INFLOW   = auto()  # paper: "inflow clepsydra with overflow tank type" — constant-head variant (§2)
    STEELYARD         = auto()  # paper: "steelyard clepsydra" / "cheng lou" — balancing lever + receiver (§2)


class FlowRateProfile(Enum):
    VARIABLE  = auto()  # head-dependent: flow slows as vessel empties (primitive outflow/inflow types)
    CONSTANT  = auto()  # maintained by overflow compensation or feedback valve (§3.1)


@dataclass
class Clepsydra:
    kind:          ClepsydraType
    flow_profile:  FlowRateProfile
    period_bce_ce: str           # approximate era, e.g. "1400 BCE", "3rd century BCE"
    culture:       str           # provenance label
    # paper: Table 1 cross-references builder, power source, and transfer mechanism for each device

    def is_mechanized(self) -> bool:
        # paper (§2, §3): mechanization requires a feedback system or a timing waterwheel
        return self.kind == ClepsydraType.STEELYARD


# ── §3.1 Feedback control systems ────────────────────────────────────────────

class FeedbackMechanism(Enum):
    NONE              = auto()  # pre-Ctesibius; sundial used post-hoc for manual correction (§3.1)
    FLOW_VALVE        = auto()  # paper: "flow regulating valve" — Ctesibius; wedge-shaped float valves (§3.1.1)
    SIPHON_ADJUSTMENT = auto()  # paper: "siphon effect" — Hero of Alexandria; height-diff adjustment (§3.1.2)
    MULTILEVEL_CASCADE = auto() # paper: "multi-level compensating floating arrow" — polyvascular constant-head (§3.1.3)
    DOUBLE_FEEDBACK   = auto()  # paper: "double-feedback control" — Su Song's volume + velocity loops (§3.2.2)


@dataclass
class FeedbackSystem:
    mechanism:   FeedbackMechanism
    volume_loop: bool   # paper: "volume feedback control" — force-balance comparator (§3.2.2)
    velocity_loop: bool # paper: "velocity feedback control" — adjusts scoop fill rate (§3.2.2)
    # paper: Su Song's waterwheel steelyard clepsydra is the only known double-feedback design


def ctesibius_feedback() -> FeedbackSystem:
    # paper §3.1.1: Ctesibius (~285–222 BCE) — float + sundial correction; earliest flow-regulating valve
    return FeedbackSystem(
        mechanism=FeedbackMechanism.FLOW_VALVE,
        volume_loop=False,
        velocity_loop=False,
    )


def su_song_feedback() -> FeedbackSystem:
    # paper §3.2.2, Fig. 9: Su Song (1088 CE) — first documented double-feedback mechanical clock
    return FeedbackSystem(
        mechanism=FeedbackMechanism.DOUBLE_FEEDBACK,
        volume_loop=True,
        velocity_loop=True,
    )


# ── §3.2 Power transmission systems ──────────────────────────────────────────

class PowerElement(Enum):
    FLOAT        = auto()  # paper: "float as power-driven element" — West + pre-8th-c China (§3.2.1)
    WATERWHEEL   = auto()  # paper: "waterwheel with timing function" — Yi Xing 723 CE onward (§3.2.2)
    SIPHON_WHEEL = auto()  # paper: "jala chakra yantra" — Bhāskarāchārya; siphon + perpetual-motion concept (§3.2.2)
    MERCURY_WHEEL = auto() # paper: "compartmented cylindrical mercury clock" — Western post-13th-c variant (§3.2.2)


class TransmissionSystem(Enum):
    ROPE_PULLEY  = auto()  # paper: float + rope hammer; West and Arab designs (§3.2.1)
    GEAR_TRAIN   = auto()  # paper: Chinese waterwheel designs post-Tang replaced rope with gears (§5)
    RATCHET      = auto()  # paper: Al-Jazari's peacock clock ratchet (~1206 CE; §3.2.2, Fig. 10)


@dataclass
class PowerDrive:
    element:      PowerElement
    transmission: TransmissionSystem
    degrees_of_freedom: int  # paper: kinematic analysis — Al-Jazari castle clock = 1 DOF, 10 members, 13 joints (§3.2.1)


# ── Escapement concept ────────────────────────────────────────────────────────

@dataclass
class EscapementRegulator:
    """
    paper §3.2.2: "waterwheel steelyard clepsydra device" (水運儀象台 escapement).
    Converts the continuous torque of a falling-water-driven waterwheel into
    discrete, regulated increments — functionally analogous to the escapement
    of a later mechanical clock.  Called 天衡 (tianheng) in Su Song's
    Xin yi xiang fa yao (1094–1096 CE).
    """
    upper_stop: bool    # paper: "upper stopping device" — holds wheel until scoop fills (§3.2.2)
    lower_lever: bool   # paper: "lower balancing lever mechanism" — weight comparator; volume feedback (§3.2.2)
    scoop_fill_rate: float  # paper: controlled by velocity feedback to set beat period (§3.2.2)

    def beat_period_seconds(self) -> float:
        # paper: the device was tuned to drive astronomical ring once per day;
        # exact period inferred from astronomical gear ratios — not stated explicitly
        return 1.0 / self.scoop_fill_rate if self.scoop_fill_rate > 0 else float("inf")


def waterwheel_escapement(scoop_fill_rate: float) -> EscapementRegulator:
    # paper §3.2.2: canonical form introduced by Yi Xing & Liang Lingzhan (723 CE Tang dynasty)
    # and perfected by Su Song (1088 CE northern Song dynasty)
    return EscapementRegulator(
        upper_stop=True,
        lower_lever=True,
        scoop_fill_rate=scoop_fill_rate,
    )


# ── §4 Su Song's clock tower as an integrative system ────────────────────────

@dataclass
class AstronomicalRing:
    """
    paper §4.1.3: hun xiang / hun tian yi — armillary sphere or celestial globe.
    Zhang Heng built the first water-driven version (~132 CE).
    Su Song's version rotated once per sidereal day to show star positions (§4.1.3).
    """
    rings: list[str]  # e.g. ["ecliptic", "equatorial", "lunar mansion", "meridian"]
    sidereal_period_hours: float  # ~23.93 for one full rotation matching the sky


@dataclass
class TimeReportingPavilion:
    """
    paper §4.2.4: time-telling tower / 报时木阁 (wooden pavilion).
    Su Song's tower had multiple floors of automated puppets announcing hours (§4.2).
    """
    levels:       int           # multi-storey; Su Song had at least 2 pavilion levels
    mechanism:    str           # "cam" or "metal_ball" (§4.2.1, §4.2.2)
    interval_ke:  int           # paper: time unit Ke = 1/100 day; 1 Ke ≈ 14.4 min (§2)


@dataclass
class ClockTower:
    """
    paper §3.2.2, §4.2.4, Fig. 18: Su Song's 水運儀象台 (shui yun yi xiang tai, 1088 CE).
    An integrative system: waterwheel + escapement + astronomical ring + timekeeping tower.
    It is the paper's central example of a fully mechanized water-powered astronomical clock.
    """
    waterwheel:   PowerDrive
    escapement:   EscapementRegulator
    astro_ring:   AstronomicalRing
    pavilion:     TimeReportingPavilion
    height_m:     float          # Su Song's tower was approximately 10 m tall
    builder:      str
    year_ce:      int

    def is_fully_mechanized(self) -> bool:
        # paper §5: fully mechanized = waterwheel drive + timing escapement + astronomical output
        return (
            self.waterwheel.element == PowerElement.WATERWHEEL
            and self.escapement.upper_stop
            and self.escapement.lower_lever
        )


def su_song_tower() -> ClockTower:
    # paper §3.2.2, Table 1: Su Song, northern Song dynasty, 1088 CE (completed)
    return ClockTower(
        waterwheel=PowerDrive(
            element=PowerElement.WATERWHEEL,
            transmission=TransmissionSystem.GEAR_TRAIN,
            degrees_of_freedom=1,
        ),
        escapement=waterwheel_escapement(scoop_fill_rate=1.0 / 24.0),
        astro_ring=AstronomicalRing(
            rings=["ecliptic", "equatorial", "28 lunar mansions", "meridian"],
            sidereal_period_hours=23.93,
        ),
        pavilion=TimeReportingPavilion(
            levels=5,            # paper: "multi-storey time-reporting and time-showing pavilion"
            mechanism="metal_ball",  # paper §4.2.2: metal balls dropped by puppet figures
            interval_ke=1,
        ),
        height_m=10.0,
        builder="Su Song",
        year_ce=1088,
    )


# ── §2 Sinking bowl as a discrete timer ──────────────────────────────────────

@dataclass
class SinkingBowl:
    """
    paper §2: semicircular copper bowl with a pinhole at the bottom.
    Used in India from ~400 BCE. Each fill-and-sink cycle = 24 min;
    60 cycles = 1 day. Produces a regular click event when the bowl
    touches the bottom — a primitive discrete timekeeping signal.
    """
    cycle_minutes: float  = 24.0   # paper: "the time required for a float to sink … was 24 min" (§2)
    cycles_per_day: int   = 60     # paper: "repeated 60 times in a day" (§2)

    def day_minutes(self) -> float:
        return self.cycle_minutes * self.cycles_per_day


# ── §3.1.3 Multi-level compensating cascade ───────────────────────────────────

@dataclass
class CompensationVessel:
    level:        int            # cascade position; higher = more upstream
    overflow_cm:  float          # weir height; sets the constant head for next vessel
    is_regulating: bool          # paper: "speed control system" vessel vs. "time display" vessel (§3.1.3, Fig. 5)


@dataclass
class CascadeClepsydra:
    """
    paper §3.1.3, Fig. 5: multi-stage compensation floating-arrow design.
    Each upstream vessel maintains the head of the one below it via overflow,
    linearising the outflow into the final timing vessel.
    Yan Su (961–1040 CE) standardised the two-vessel form (lian hua lou).
    """
    vessels: list[CompensationVessel]
    indicator_arrow: str  # paper: "qian chi" — arrow or rod read against scale markings (§2)

    def regulating_count(self) -> int:
        return sum(1 for v in self.vessels if v.is_regulating)


# ── §3.2.2 Al-Jazari's ratchet timing mechanism ──────────────────────────────

@dataclass
class RatchetTimingDevice:
    """
    paper §3.2.2, Fig. 10: Al-Jazari (~1206 CE) peacock clock tipping-bucket ratchet.
    Planar mechanism: 7 members, 11 joints, 1 DOF.
    Functionally analogous to the Chinese waterwheel steelyard clepsydra device
    but arrived at independently via the Arab tradition of tipping-bucket automata.
    """
    members: int  = 7
    joints:  int  = 11
    dof:     int  = 1
    trigger: str  = "tipping_bucket"  # paper: "tipping bucket in peacock fountains" (§2)

    def grubler_check(self) -> int:
        # Grübler formula for planar mechanisms: DOF = 3(n-1) - 2j
        # paper does not use the formula explicitly but reports DOF as 1
        n, j = self.members, self.joints
        return 3 * (n - 1) - 2 * j


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_clepsydra_typology() -> None:
    # illustrates §2: the six canonical types and their flow-rate profiles
    outflow = Clepsydra(
        kind=ClepsydraType.OUTFLOW,
        flow_profile=FlowRateProfile.VARIABLE,
        period_bce_ce="1400 BCE",
        culture="Egypt/Babylon",
    )
    overflow = Clepsydra(
        kind=ClepsydraType.OVERFLOW_INFLOW,
        flow_profile=FlowRateProfile.CONSTANT,
        period_bce_ce="3rd century BCE",
        culture="Greece",
    )
    assert outflow.flow_profile == FlowRateProfile.VARIABLE
    assert overflow.flow_profile == FlowRateProfile.CONSTANT
    assert not outflow.is_mechanized()


def test_example_feedback_evolution() -> None:
    # illustrates §3.1: progression from no feedback → flow valve → double feedback
    none_fb   = FeedbackSystem(FeedbackMechanism.NONE,         False, False)
    ctes_fb   = ctesibius_feedback()
    su_fb     = su_song_feedback()

    assert not none_fb.volume_loop
    assert not ctes_fb.volume_loop
    assert su_fb.volume_loop and su_fb.velocity_loop
    assert su_fb.mechanism == FeedbackMechanism.DOUBLE_FEEDBACK


def test_example_escapement_beat() -> None:
    # illustrates §3.2.2: waterwheel escapement converts continuous flow to discrete beats
    esc = waterwheel_escapement(scoop_fill_rate=1.0 / 864.0)  # 1 beat per ~14.4 min (1 Ke)
    period = esc.beat_period_seconds()
    assert period == 864.0
    assert esc.upper_stop and esc.lower_lever


def test_example_sinking_bowl_timer() -> None:
    # illustrates §2: sinking bowl as a primitive discrete interval device
    bowl = SinkingBowl()
    assert bowl.day_minutes() == 1440.0  # 24 h × 60 min


def test_example_cascade_constant_head() -> None:
    # illustrates §3.1.3: multi-level cascade maintains constant outflow head
    lotus = CascadeClepsydra(
        vessels=[
            CompensationVessel(level=2, overflow_cm=5.0, is_regulating=True),
            CompensationVessel(level=1, overflow_cm=3.0, is_regulating=False),
        ],
        indicator_arrow="qian chi",
    )
    assert lotus.regulating_count() == 1


def test_example_su_song_tower() -> None:
    # illustrates §3.2.2 + §4: Su Song's clock tower as a fully integrated system
    tower = su_song_tower()
    assert tower.is_fully_mechanized()
    assert tower.waterwheel.element == PowerElement.WATERWHEEL
    assert tower.waterwheel.transmission == TransmissionSystem.GEAR_TRAIN
    assert tower.astro_ring.sidereal_period_hours < 24.0
    assert tower.pavilion.levels >= 2


def test_example_aljazari_ratchet() -> None:
    # illustrates §3.2.2: Al-Jazari's tipping-bucket ratchet (1206 CE) — independent escapement
    r = RatchetTimingDevice()
    assert r.dof == 1
    computed = r.grubler_check()  # 3*(7-1) - 2*11 = 18 - 22 = -4, not 1
    # NOTE: Grübler gives -4 here, which disagrees with the paper's "1 DOF" claim.
    # The discrepancy suggests higher-pair joints or the paper's diagram uses a
    # different joint count than the text reports.  The formula is here to surface
    # the inconsistency, not to resolve it.
    assert computed == -4  # Grübler result; paper's reported DOF is stored in r.dof


def test_example_power_drive_comparison() -> None:
    # illustrates §3.2 Table 1: float-driven vs waterwheel-driven; transition ~9th century
    float_drive = PowerDrive(
        element=PowerElement.FLOAT,
        transmission=TransmissionSystem.ROPE_PULLEY,
        degrees_of_freedom=1,
    )
    wheel_drive = PowerDrive(
        element=PowerElement.WATERWHEEL,
        transmission=TransmissionSystem.GEAR_TRAIN,
        degrees_of_freedom=1,
    )
    # paper §3.2.2: waterwheel provides constant torque; float requires manual pot-swap
    assert float_drive.element != wheel_drive.element
    assert float_drive.transmission != wheel_drive.transmission


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: kinematic graph reconstruction — paper models mechanisms as planar
#   graphs (members/joints/DOF) but the full graph structure is not described in text;
#   would require digitising Figs 6, 9, 10 to encode correctly
# uncovered: cultural transmission routes (China → Korea → Japan; Yuan + Muslim → Korea) —
#   §2 narratives with no computable structure; better represented as a prose note
# uncovered: mercury wheel (Alfonso X, 13th-c Western variant) — §3.2.2 + Fig. 12;
#   mechanism is a compartmented rotating drum, interesting but tertiary to the paper's
#   main thread and would duplicate the waterwheel model closely
# uncovered: astronomical calendar mechanism (rui lun ming jia / 28 lunar mansions) —
#   §4.1.4; date-counting gear requires detailed gear-ratio data not given in the paper
# uncovered: time-reporting cam mechanism (§4.2.1) — wooden-man automata driven by
#   cams; no quantitative parameters given; stub would add little beyond the pavilion model
# uncovered: air-whistle time-reporting (§4.2.3) — Plato's alarm clock / Al-Jazari variant;
#   acoustics not modelled; single sentence in the paper
