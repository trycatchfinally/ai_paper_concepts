"""
Hero of Alexandria (trans. Greenwood, ed. Woodcroft, 1851) — "The Pneumatics of Hero of Alexandria"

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

# ── Core Physical Principles (Introduction) ───────────────────────────────────

class VoidTheory(Enum):
    """Hero's survey of competing vacuum doctrines (Introduction)."""
    NO_VOID_AT_ALL       = auto()   # Aristotelian: no vacuum anywhere
    DISTRIBUTED_VOID     = auto()   # Hero's adopted view: vacuum dispersed in minute
                                    # interstices between particles, like air between
                                    # grains of sand on a sea shore

# Hero's particle model: matter has minute interstitial void spaces.
# Compression forces particles into those voids; elasticity restores them.
# Hero: "as in the case of horn shavings and sponge" (Introduction).

@dataclass
class Air:
    """Hero's physical model of air (Introduction)."""
    compressed: bool = False        # paper: particles forced into void spaces by external pressure
    # Key claim: continuous void cannot exist naturally; only produced artificially
    # by suction (as in cupping-glass or physician's egg-cup).

# ── Equilibrium Principle for Liquids (§1) ────────────────────────────────────

@dataclass
class LiquidSurface:
    """Hero's equilibrium theorem: a liquid at rest has a surface spherical and
    concentric with the earth (§1). Used to explain siphon operation."""
    radius_from_earth_centre: float  # paper: surface of every liquid body when at rest
                                     # is spherical and concentric with that of the earth

def is_in_equilibrium(surface: LiquidSurface, earth_radius: float) -> bool:
    """Liquid is at rest iff its surface is spherical & concentric (§1)."""
    return abs(surface.radius_from_earth_centre - earth_radius) < 1e-9

# ── Siphon Family (§§1–5) ─────────────────────────────────────────────────────

class SiphonType(Enum):
    BENT          = auto()   # §1  — simple U-tube; the "bent siphon" (diabetes)
    CONCENTRIC    = auto()   # §2  — inner tube inside outer; "inclosed diabetes"
    FLOATING      = auto()   # §3  — inner leg on floating basin → uniform discharge
    ADJUSTABLE    = auto()   # §4  — screw-driven inner leg height → variable uniform flow

@dataclass
class Siphon:
    kind: SiphonType
    inner_leg_height: float   # height of inner (submerged) leg opening above vessel bottom
    outer_leg_depth: float    # how far outer mouth hangs below liquid surface
                              # paper: "excess of the outer leg" determines flow velocity (§2)

    def flows(self) -> bool:
        """Siphon flows iff outer mouth is below liquid surface and tube is primed (§1)."""
        return self.outer_leg_depth > 0

    def flow_is_uniform(self) -> bool:
        """Discharge is uniform iff outer leg excess is constant (§§3–4).
        Floating basin (§3) keeps excess constant as vessel empties."""
        return self.kind in (SiphonType.FLOATING, SiphonType.ADJUSTABLE)

@dataclass
class AirWithdrawalDevice:
    """§5: Auxiliary vessel used to prime large siphons without mouth-suction.
    Water draining from the device pulls air from the siphon, replacing
    the need for a human to suck the tube."""
    holding_volume: float   # must exceed volume of siphon tube

# ── Air-Lock Control Valve (§6) ───────────────────────────────────────────────

@dataclass
class ThumbVentGlobe:
    """§6: Perforated bronze globe + vent-tube. Closing the vent traps liquid;
    opening it admits air so liquid falls. Paper calls the vent-tube CD; the
    globe has sieve-like holes at the bottom."""
    vent_closed: bool = True   # paper: press thumb on aperture C to retain liquid
    liquid_volume: float = 0.0

    def can_discharge(self) -> bool:
        return not self.vent_closed   # air must enter for liquid to flow (§6)

# ── One-Way Valve (§10) ───────────────────────────────────────────────────────

@dataclass
class HingedPlateValve:
    """§10: Two polished bronze rectangles joined by hinges; hole in one plate.
    Pressure opens it from outside; back-pressure closes it. Hero calls this
    the 'assarium' valve (from Latin). First appearance of a check-valve
    described mechanically."""
    plate_a_has_hole: bool = True    # plate ABCD: the fixed plate with central hole
    # plate EFGH: the flap that opens outward under pressure, closes on backflow

# ── Thermally Actuated Devices (§§11, 37–38, 60, 70) ─────────────────────────

@dataclass
class FireAltarActuator:
    """Heated air in sealed altar expands, drives liquid through tube to create
    effects (libation, door-opening, dancing figures). Core mechanism for
    several propositions."""
    altar_volume: float               # sealed air chamber beneath/within altar
    connected_liquid_volume: float    # liquid reservoir displaced by expanding air

    def effect_on_fire(self) -> str:
        # §11: heat → air expands → liquid rises through tube → libation figure pours
        # §37: heat → air expands → liquid fills hanging vessel → chains open temple doors
        # §70: heat → air drives figures that appear to dance
        return "air_expands_displaces_liquid"

    def effect_on_extinction(self) -> str:
        # §37: fire out → rarefied air escapes through pores → siphon draws liquid back
        # → vessel empties → counterweight closes doors
        return "air_contracts_liquid_returns"

@dataclass
class TempleDoorsWithCounterweight:
    """§37: Doors opened by fire, closed by counterweight when fire dies.
    Paper notes quicksilver may substitute for water (heavier, fire-resistant)."""
    suspended_vessel_weight: float   # rises as liquid fills it, pulls door chains
    counterweight: float             # descends when vessel empties, closes doors
    door_open: bool = False

    def update(self, liquid_in_vessel: float) -> None:
        # doors open when suspended vessel > counterweight, close otherwise
        self.door_open = liquid_in_vessel * 1.0 > self.counterweight

@dataclass
class LeatherBagActuator:
    """§38: Alternative door mechanism. Heated air inflates leather bag; bag rising
    lifts a weight that opens the doors via chain. Simpler than liquid-vessel version."""
    bag_inflated: bool = False

# ── Coin-Operated Sacrificial Vessel (§21) ────────────────────────────────────

@dataclass
class CoinOperatedDispenser:
    """§21: Five-drachma coin lands on pan of a lever; pan side descends, lifting
    the lid off an outlet tube, allowing water to flow. Coin falls off → lid
    returns → flow stops. Earliest documented coin-operated device."""
    lid_weight: float          # heavier than pan alone, lighter than pan + coin
    pan_weight: float
    coin_weight: float = 0.0   # 0 when no coin present

    def lid_is_open(self) -> bool:
        return (self.pan_weight + self.coin_weight) > self.lid_weight

# ── Automaton Drinker Family (§§28–30) ────────────────────────────────────────

class AutomatonDrinkTrigger(Enum):
    TIMED_BY_SIPHON   = auto()   # §28: drinks only when siphon discharges from upper vessel
    PAN_ROTATION      = auto()   # §29: Pan figure rotates, cup intercepts stream → empties pedestal
    ALWAYS_ON_DEMAND  = auto()   # §30: drinks whenever cup is offered; no running water needed

@dataclass
class DrinkingAnimalAutomaton:
    """§§28–30: Bronze animal figure whose mouth connects to a sealed pedestal.
    Air enters through the mouth when pedestal interior is under-pressure, drawing
    offered liquid inward, simulating drinking."""
    trigger: AutomatonDrinkTrigger
    pedestal_sealed: bool = True  # §§28–29 require sealed pedestal; §30 does not

    def will_drink(self, cup_offered: bool, pedestal_empty: bool) -> bool:
        if not cup_offered:
            return False
        if self.trigger == AutomatonDrinkTrigger.ALWAYS_ON_DEMAND:
            # §30: hair-fine hole in siphon tube equalises levels; immersing mouth
            # makes outer leg longer → siphon flows
            return True
        # §§28–29: drink only during pedestal-emptying phase
        return pedestal_empty

# ── Aeolipile / Reaction Steam Turbine (§50) ──────────────────────────────────

@dataclass
class Aeolipile:
    """§50 ('The Steam-Engine'): cauldron over fire → steam rises through bent
    tube EFG into hollow sphere HK → exits through two bent nozzles at right
    angles to the rotation axis → reaction torque spins the sphere on pivot LM.
    First documented reaction turbine."""
    cauldron_volume: float
    ball_radius: float
    nozzle_count: int = 2      # two nozzles at opposite ends of a diameter
    # nozzles bent perpendicular to the axis → equal and opposite reaction forces
    # paper: "bent in opposite directions, the bends being at right angles" (§50)
    spinning: bool = False

    def apply_heat(self) -> None:
        # steam pressure → exits nozzles → Newton's third law reaction → rotation
        self.spinning = True

# ── Force Pump / Fire Engine (§27) ────────────────────────────────────────────

@dataclass
class ForcePump:
    """§27 ('The Fire-Engine'): twin-cylinder double-acting pump with check valves
    and rotating nozzle. First detailed description of a double-acting piston pump
    for fire-fighting."""
    cylinder_count: int = 2          # two bronze cylinders bored on a lathe
    # Pistons connected by rocker beam (works alternately about central pin)
    # Each cylinder: inlet check valve (hemispherical cup) + outlet check valve (assarium)
    # Common outlet tube T with rotating joint M' for aiming the stream
    rotating_nozzle: bool = True     # paper: upper tube turns to aim water (§27)

    def stroke(self, piston_descending: int) -> str:
        """Descending piston: closes inlet, opens outlet → water forced up.
        Ascending piston: opens inlet, closes outlet → water drawn in."""
        return "water_forced_out" if piston_descending else "water_drawn_in"

# ── Self-Trimming Lamp (§33) ──────────────────────────────────────────────────

@dataclass
class SelfTrimmingLamp:
    """§33: Cork float on oil surface; float sinks as oil is consumed; rack on float
    engages toothed wheel which pushes wick forward. Self-regulating feedback loop."""
    oil_level: float              # decreases as oil burns
    wick_extension: float = 0.0   # increases as oil_level falls via rack-and-pinion

    def tick(self, oil_burned: float) -> None:
        drop = min(oil_burned, self.oil_level)
        self.oil_level     -= drop
        self.wick_extension += drop   # proportional advance; rack:wheel:wick chain

# ── Water Clock / Clepsydra (§63) ─────────────────────────────────────────────

@dataclass
class QuantityClepsydra:
    """§63: Air-vent clepsydra that meters fixed volumes. A clepsydra (water-clock
    vessel with small leak hole) hangs from a lever inside a sealed pedestal.
    Sliding a counterweight along the lever arm lifts the clepsydra further out
    of the pedestal's water pool, uncovering the air-vent for longer, allowing
    more wine to flow from the vessel above. Notched rod indexes preset quantities."""
    lever_notch_positions: list[float]   # distances from fulcrum; calibrated by experiment
    weight_position: float = 0.0        # paper: "make notches in the rod and register the quantities" (§63)

    def flow_duration(self) -> float:
        """Longer lever arm → clepsydra higher → vent open longer → more wine flows."""
        return self.weight_position   # monotonically proportional

# ── Programmable Multi-Liquid Vessel (§32) ────────────────────────────────────

@dataclass
class MultiCompartmentSelector:
    """§32: Vessel divided into N chambers each containing a different wine.
    A rotating inner tube (valve body) has one hole; weighted balls of different
    masses rotate it to different angular positions, selecting the active chamber.
    Paper: 'take several balls of lead, varying in weight' (§32)."""
    compartment_count: int
    valve_angle: float = 0.0        # paper: inner tube E'F' rotates to align hole with Y, A', C'
    return_weight: float = 1.0      # counterweight K' returns valve to closed when ball removed

    def select_compartment(self, ball_weight: float) -> int:
        """Heavier ball → larger torque → greater rotation → higher compartment index."""
        # simplified: each unit of weight maps to one compartment step
        return min(int(ball_weight), self.compartment_count - 1)

# ── Bird-Song Automaton with Rotating Owl (§§14–15) ───────────────────────────

@dataclass
class SingingBirdAutomaton:
    """§§14–15: Air expelled through water-dipped pipes produces bird-calls.
    §15 adds a cyclic vessel: fills → siphon drains → fills again; a chain
    driven by the draining vessel rotates an owl figurine toward the birds
    (silencing them) then back away (allowing song). First documented
    intermittent automaton with reversing mechanism."""
    pipe_submerged_depth: float    # deeper submersion → gurgling black-cap note (§14)
    owl_facing_birds: bool = False # owl facing → birds silent; owl away → birds sing

    def birds_singing(self) -> bool:
        return not self.owl_facing_birds

@dataclass
class OscillatingOwlMechanism:
    """§15: Weight Y and vessel Z connected by chain via pulleys to rotating tube OP.
    While vessel B drains into Z: Z heavy → tube rotates → owl faces birds.
    When Z drains via internal siphon: Y preponderates → owl turns away."""
    draining_vessel_weight: float
    counterweight: float

    def owl_faces_birds(self) -> bool:
        return self.draining_vessel_weight > self.counterweight

# ── Hercules-Dragon Mechanical Scene (§40) ────────────────────────────────────

@dataclass
class HerculesDragonScene:
    """§40: Lifting apple → cone H unseated from cone EF → water flows from vessel AD
    into BC → expels air through whistle pipe → serpent hisses. Simultaneously
    releases trigger TU holding Hercules' bow → arrow fires.
    Compound event: one input (apple lifted) triggers two simultaneous outputs."""
    apple_lifted: bool = False
    arrow_fired: bool = False
    serpent_hissing: bool = False

    def update(self, apple_lifted: bool) -> None:
        self.apple_lifted   = apple_lifted
        self.arrow_fired    = apple_lifted   # trigger cord released
        self.serpent_hissing = apple_lifted  # water-driven air whistle activated

# ── Syringe / Pyulcos (§57) ───────────────────────────────────────────────────

@dataclass
class Syringe:
    """§57 ('Description of a Syringe'): outer tube AB, inner piston tube CD with
    plate piston. Pulling CD out creates partial vacuum → draws pus through fine
    tip GH. Pushing CD in injects liquid. Paper calls it a 'pyulcus'."""
    piston_position: float = 0.0   # 0 = fully pushed in, 1 = fully withdrawn

    def draw_fluid(self, amount: float) -> float:
        """Withdraw piston → suction draws fluid through narrow tip."""
        self.piston_position = min(1.0, self.piston_position + amount)
        return amount

    def inject_fluid(self, amount: float) -> float:
        """Depress piston → forces fluid out through tip."""
        self.piston_position = max(0.0, self.piston_position - amount)
        return amount

# ── Harmonious Goblets (§13) ──────────────────────────────────────────────────

@dataclass
class HarmoniousGoblets:
    """§13 ('Two Vessels … called harmonious goblets'): wine vessel will not pour
    until water is poured into the paired vessel, which drives air through a
    connecting tube into the wine vessel, priming its siphon. Both discharge
    simultaneously and stop together. Coupled pneumatic interlock."""
    wine_vessel_siphon_primed: bool = False
    water_vessel_filled: bool = False

    def wine_flows(self) -> bool:
        """Wine will not flow until water vessel is filled (§13)."""
        return self.wine_vessel_siphon_primed and self.water_vessel_filled

# ── Solar-Powered Fountain (§47) ──────────────────────────────────────────────

@dataclass
class SolarFountain:
    """§47: Globe EF exposed to sun. Solar heating expands enclosed air →
    drives liquid through siphon G into funnel/pedestal. In shade, air cools,
    contracts, siphon draws liquid back. Repeats with each sunlight cycle.
    Hero's only solar-powered device."""
    sun_shining: bool = False
    liquid_in_globe: float = 1.0

    def update(self, sun_shining: bool) -> None:
        if sun_shining and self.liquid_in_globe > 0:
            self.liquid_in_globe -= 0.1   # heat drives liquid out
        elif not sun_shining and self.liquid_in_globe < 1.0:
            self.liquid_in_globe += 0.1   # cooling draws liquid back

# ── Compressed-Air Jet (§9) ───────────────────────────────────────────────────

@dataclass
class CompressedAirJet:
    """§9: Globe with pump piston (YZ in tube TUQ) and one-way assarium valve W.
    Pumping repeatedly compresses air into globe; rotating nozzle RS then releases
    stored air, driving water out in a jet. First documented pressure vessel + pump
    + release-valve combination."""
    stored_air_pressure: float = 1.0   # relative; 1.0 = ambient
    liquid_in_globe: float = 0.5       # fill to ~half before pressurising (§9)
    nozzle_open: bool = False

    def pump_stroke(self) -> None:
        """Each downward stroke of piston YZ forces more air through valve W."""
        self.stored_air_pressure += 0.2   # paper: "by repeating this frequently" (§9)

    def release(self) -> float:
        """Open nozzle → compressed air expands → drives liquid out."""
        self.nozzle_open = True
        expelled = self.liquid_in_globe
        self.liquid_in_globe = 0.0
        self.stored_air_pressure = 1.0
        return expelled

# ── Float-Controlled Constant-Level Vessel (§20) ─────────────────────────────

@dataclass
class FloatValveReservoir:
    """§20: Cork float K on trough GH; connected via lever EF to plug on pipe CD
    from upper reservoir AB. When trough level drops (goblet drawn), cork sinks,
    opens pipe, reservoir replenishes trough until float rises and closes pipe.
    Prototype of the ball-cock / toilet-cistern float valve."""
    trough_level: float = 1.0    # normalised 0–1
    pipe_open: bool = False

    def update(self, drawn: float) -> None:
        self.trough_level = max(0.0, self.trough_level - drawn)
        self.pipe_open = self.trough_level < 1.0   # cork sinks → pipe opens
        if self.pipe_open:
            self.trough_level = min(1.0, self.trough_level + 0.2)

# ── Proportional Wine-Water Mixer (§24) ───────────────────────────────────────

@dataclass
class ProportionalMixer:
    """§24: Vessel AB (base area 2×) connected to vessel CD (base area 1×) via tube ST.
    Equal depth of water in AB fills half the equivalent depth in CD, displacing
    equal air volume into wine vessel EF, which drives equal wine volume into OX.
    Result: mixed pipe QW delivers 2:1 water:wine. Ratio set by cross-section areas."""
    water_vessel_area: float    # paper: "base of AB must be twice as great as that of CD" (§24)
    wine_vessel_area: float

    def mixture_ratio(self) -> float:
        """Volume ratio of water to wine in the discharge pipe."""
        return self.water_vessel_area / self.wine_vessel_area

# ── Steam-Levitated Sphere (§45) ──────────────────────────────────────────────

@dataclass
class SteamLevitatedSphere:
    """§45 ('A Jet of Steam supporting a Sphere'): steam from covered cauldron rises
    through tube into open hemisphere; jet suspends light ball. Demonstrates
    fluid-dynamic levitation (cf. modern Bernoulli demonstrators)."""
    ball_weight: float
    steam_pressure: float = 0.0

    def ball_floating(self) -> bool:
        return self.steam_pressure >= self.ball_weight

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_siphon_flow_condition() -> None:
    # §1: outer mouth below surface → siphon flows; level with surface → equilibrium
    s = Siphon(SiphonType.BENT, inner_leg_height=0.1, outer_leg_depth=0.0)
    assert not s.flows()
    s.outer_leg_depth = 0.05
    assert s.flows()

def test_example_uniform_discharge() -> None:
    # §3: floating siphon keeps outer-leg excess constant → uniform flow
    floating = Siphon(SiphonType.FLOATING, inner_leg_height=0.0, outer_leg_depth=0.1)
    fixed    = Siphon(SiphonType.BENT,     inner_leg_height=0.0, outer_leg_depth=0.1)
    assert floating.flow_is_uniform()
    assert not fixed.flow_is_uniform()

def test_example_thumb_vent_globe() -> None:
    # §6: thumb closes vent → liquid retained; thumb off → liquid flows
    g = ThumbVentGlobe(vent_closed=True, liquid_volume=1.0)
    assert not g.can_discharge()
    g.vent_closed = False
    assert g.can_discharge()

def test_example_coin_dispenser() -> None:
    # §21: coin weight tips lever → lid lifts → water flows
    d = CoinOperatedDispenser(lid_weight=10.0, pan_weight=4.0)
    assert not d.lid_is_open()
    d.coin_weight = 7.0   # 5-drachma coin
    assert d.lid_is_open()
    d.coin_weight = 0.0   # coin falls off
    assert not d.lid_is_open()

def test_example_aeolipile_spins() -> None:
    # §50: heat applied → steam exits nozzles → sphere spins
    a = Aeolipile(cauldron_volume=2.0, ball_radius=0.1)
    assert not a.spinning
    a.apply_heat()
    assert a.spinning

def test_example_fire_temple_doors() -> None:
    # §37: fire → liquid fills vessel → vessel heavier than counterweight → doors open
    d = TempleDoorsWithCounterweight(suspended_vessel_weight=5.0, counterweight=3.0)
    d.update(liquid_in_vessel=4.0)
    assert d.door_open
    d.update(liquid_in_vessel=0.0)
    assert not d.door_open

def test_example_drinking_automaton_demand() -> None:
    # §30: always-on-demand animal drinks whenever cup is presented
    a = DrinkingAnimalAutomaton(AutomatonDrinkTrigger.ALWAYS_ON_DEMAND)
    assert not a.will_drink(cup_offered=False, pedestal_empty=False)
    assert a.will_drink(cup_offered=True, pedestal_empty=False)

def test_example_self_trimming_lamp() -> None:
    # §33: oil consumed → float sinks → wick advances
    lamp = SelfTrimmingLamp(oil_level=1.0, wick_extension=0.0)
    lamp.tick(oil_burned=0.3)
    assert abs(lamp.oil_level - 0.7) < 1e-9
    assert abs(lamp.wick_extension - 0.3) < 1e-9

def test_example_proportional_mixer() -> None:
    # §24: 2:1 area ratio gives 2:1 water:wine mixture
    m = ProportionalMixer(water_vessel_area=2.0, wine_vessel_area=1.0)
    assert m.mixture_ratio() == 2.0

def test_example_force_pump_strokes() -> None:
    # §27: alternating pistons — one descends (forces water), one ascends (draws water)
    p = ForcePump()
    assert p.stroke(piston_descending=1) == "water_forced_out"
    assert p.stroke(piston_descending=0) == "water_drawn_in"

def test_example_hercules_dragon() -> None:
    # §40: lifting apple simultaneously fires arrow and triggers hiss
    scene = HerculesDragonScene()
    scene.update(apple_lifted=True)
    assert scene.arrow_fired and scene.serpent_hissing
    scene.update(apple_lifted=False)
    assert not scene.arrow_fired and not scene.serpent_hissing

def test_example_float_valve_reservoir() -> None:
    # §20: drawing from goblet empties trough → float sinks → pipe opens → refills
    r = FloatValveReservoir(trough_level=1.0)
    assert not r.pipe_open
    r.update(drawn=0.5)
    assert r.pipe_open   # float sank, pipe opened

def test_example_solar_fountain() -> None:
    # §47: sun on globe → liquid driven out; shade → liquid drawn back
    f = SolarFountain(sun_shining=False, liquid_in_globe=1.0)
    f.update(sun_shining=True)
    assert f.liquid_in_globe < 1.0
    f.update(sun_shining=False)
    assert f.liquid_in_globe > 0.0  # some liquid drawn back

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: §8 varying-proportion pitcher — valve-controlled chamber fill;
#             interesting but structurally similar to §6/§22; omitted to avoid
#             duplication
# uncovered: §19/§20 constant-level goblet (decorative variant) — FloatValveReservoir
#             covers the float-valve principle; §19 is a simpler air-lock version
# uncovered: §§43–44 tipper vessel / multi-siphon bird notes — mechanical detail
#             (tilting vessel on pivots) is illustrative but adds no new principle
#             beyond §15's cycle mechanism
# uncovered: §46 glass-globe world model — more cosmological display than
#             pneumatic mechanism; no unique mechanism to model
# uncovered: §§53, 55 complex multi-phase vessels — intricate but reduce to
#             nested siphon states; adequate coverage via SiphonType taxonomy
# uncovered: §§71–73 self-filling lamps (oil-and-water variants) — covered
#             by the SelfTrimmingLamp principle; lamp variants differ only in
#             the replenishment path, not the feedback logic
# uncovered: §§76–77 water-organ (hydraulis) — pipe-organ driven by water or
#             windmill; major Ctesibian invention but description here is very
#             brief (two propositions); full treatment would need music-theory context
# uncovered: §78 illusionist decapitation automaton — Hero's description is
#             incomplete in all manuscript copies; no drawing survives; no
#             implementable mechanism to model
# uncovered: mathematical proofs (spherical-surface equilibrium proof in §1,
#             Archimedean floating-body argument in Introduction) — geometric
#             proofs; code adds no insight over the text
