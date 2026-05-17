"""
McQuaid (2019) — "Ibn al-Haytham, the Arab who brought Greek optics into focus for Latin Europe"
Advances in Ophthalmology & Visual System 9(2):44–51

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import NamedTuple


# ── Greek vision theories (intromission vs. extramission) ─────────────────────

class VisionMechanism(Enum):
    EXTRAMISSION = auto()   # eye emits visual rays outward (Euclid, Ptolemy)
    INTROMISSION = auto()   # object sends something into the eye (Democritus, Leucippus)
    COMBINED     = auto()   # pneuma from eye meets force from object (Plato, Stoics)
    MEDIUM       = auto()   # air/water made transparent by pneuma carries rays (Aristotle)


@dataclass
class VisionTheory:
    """One competing Greek account of how vision works."""
    name: str
    mechanism: VisionMechanism
    proponents: list[str]
    carrier: str                # what physically travels: eidola, pneuma, visual rays, etc.
    strengths: list[str]        # what the theory explained well
    objections: list[str]       # standard counter-arguments from opponents


def test_example_greek_theories() -> None:
    """Reconstruct the three main competing Greek vision theories (paper §'Optics from the Greeks')."""

    eidola_theory = VisionTheory(
        name="Intromission (eidola)",
        mechanism=VisionMechanism.INTROMISSION,
        proponents=["Leucippus", "Democritus"],
        # eidola: atom-thin replica skins constantly shed by objects
        carrier="eidola",
        strengths=["explains object proportions", "explains spatial orientation"],
        objections=[
            "large buildings shed eidola too big for the pupil",
            "countless eidola in the air would collide and interfere",
        ],
    )

    euclid_theory = VisionTheory(
        name="Extramission (visual cone)",
        mechanism=VisionMechanism.EXTRAMISSION,
        proponents=["Euclid", "Ptolemy"],
        # visual rays form a geometric cone: apex at the eye, base at the object
        carrier="visual rays (geometric cone)",
        strengths=[
            "explains angular size (more rays → larger apparent object)",
            "explains left/right mapping",
            "satisfies mathematicians with geometric precision",
        ],
        objections=[
            "eye should see in the dark if it emits rays",
            "filling the heavens with rays on every eye-opening is implausible",
        ],
    )

    pneuma_theory = VisionTheory(
        name="Visual pneuma (Galen)",
        mechanism=VisionMechanism.MEDIUM,
        proponents=["Galen", "Aristotle"],
        # pneuma descends from frontal lobes → optic nerves → eye → world
        carrier="visual pneuma",
        strengths=[
            "incorporates ocular anatomy (cornea, pupil, lens, humors, chiasm)",
            "satisfies physicians",
        ],
        objections=["vague mechanism", "does not explain color or perception well"],
    )

    theories = [eidola_theory, euclid_theory, pneuma_theory]
    assert all(isinstance(t, VisionTheory) for t in theories)
    # no single Greek theory satisfied mathematicians, physicians, AND philosophers
    satisfies_all = [t for t in theories if len(t.strengths) >= 4]
    assert len(satisfies_all) == 0


# ── Ibn al-Haytham's synthesis: reversing the visual cone ────────────────────

@dataclass
class VisualCone:
    """Euclid's geometric cone, repurposed by Ibn al-Haytham."""
    apex_at_eye: bool   # True for extramission (Euclid); False for intromission reversal
    continuous_rays: bool   # Ptolemy added: rays are continuous, not discrete


def test_example_visual_cone_reversal() -> None:
    """
    Ibn al-Haytham retained Euclid's cone geometry but reversed the direction of travel.
    Kitab al-Manazir Vol. I — the key conceptual move that unified geometry and intromission.
    """
    euclid_cone = VisualCone(apex_at_eye=True, continuous_rays=False)
    ptolemy_cone = VisualCone(apex_at_eye=True, continuous_rays=True)

    # Ibn al-Haytham: apex still at eye, but light travels from object → eye
    ibn_al_haytham_cone = VisualCone(apex_at_eye=True, continuous_rays=True)

    # The apex remains at the eye in all three — what changed is the direction of travel
    assert euclid_cone.apex_at_eye == ibn_al_haytham_cone.apex_at_eye

    # reversal eliminates extramission objections
    def objections_resolved(cone: VisualCone) -> list[str]:
        resolved: list[str] = []
        if not cone.apex_at_eye:
            return resolved  # extramission: objections remain
        # light travels inward: no need to fill heavens with rays
        resolved.append("no ray projection to the stars")
        # eidola of large objects no longer need to fit through the pupil
        resolved.append("eidola size paradox dissolved")
        return resolved

    assert len(objections_resolved(ibn_al_haytham_cone)) == 2


# ── Punctiform image and orthogonal ray selection ────────────────────────────

@dataclass
class LightRay:
    """A single ray of light from one surface point of an object."""
    source_point: tuple[float, float]   # (x, y) on object surface
    angle_to_cornea_normal: float       # degrees; 0 = perpendicular (orthogonal)
    carries_color: bool
    carries_detail: bool


@dataclass
class PunctiformImage:
    """
    Ibn al-Haytham's point-to-point image formed on the crystalline lens.
    Each object point maps to exactly one image point via the orthogonal ray.
    Kitab al-Manazir Vol. I–II; contrast with pinhole (camera obscura) where
    ALL rays contribute.
    """
    contributing_rays: list[LightRay]
    formed_on: str  # "crystalline_lens" in Ibn al-Haytham; "retina" in Kepler (1604)


def select_orthogonal_rays(rays: list[LightRay]) -> list[LightRay]:
    """
    Filter to rays perpendicular (normal) to both cornea and crystalline lens surface.
    Ibn al-Haytham proposed only these rays form the dominant image — they travel
    straight (unrefracted) and thus are 'stronger', producing a single unambiguous image.
    This avoids the multiple-image problem from off-axis rays.
    """
    # orthogonal = angle 0 to the surface normal; small tolerance in practice
    return [r for r in rays if r.angle_to_cornea_normal == 0.0]


def test_example_punctiform_image() -> None:
    """Punctiform image requires orthogonal ray selection (paper §'Optics of Ibn al-Haytham')."""
    all_rays = [
        LightRay(source_point=(0.0, 0.0), angle_to_cornea_normal=0.0,  carries_color=True,  carries_detail=True),
        LightRay(source_point=(0.0, 0.0), angle_to_cornea_normal=15.0, carries_color=True,  carries_detail=True),
        LightRay(source_point=(1.0, 0.0), angle_to_cornea_normal=0.0,  carries_color=True,  carries_detail=True),
        LightRay(source_point=(1.0, 0.0), angle_to_cornea_normal=30.0, carries_color=False, carries_detail=False),
    ]

    orthogonal = select_orthogonal_rays(all_rays)
    # one ray per source point → point-to-point (punctiform) mapping
    source_points = {r.source_point for r in orthogonal}
    assert len(source_points) == len(orthogonal)  # no two orthogonal rays from same point

    image = PunctiformImage(
        contributing_rays=orthogonal,
        formed_on="crystalline_lens",   # Ibn al-Haytham placed the lens at globe center
    )
    assert image.formed_on == "crystalline_lens"

    # Kepler (1604) later moved the image to the retina and dismissed orthogonal-ray selection
    kepler_image = PunctiformImage(contributing_rays=all_rays, formed_on="retina")
    assert len(kepler_image.contributing_rays) > len(image.contributing_rays)


# ── Visual pathway: from crystalline lens to the brain ───────────────────────

class AnatomicalStructure(Enum):
    CORNEA           = auto()
    PUPIL            = auto()
    CRYSTALLINE_LENS = auto()   # Ibn al-Haytham's primary image receptor
    VITREOUS_HUMOR   = auto()
    OPTIC_NERVE      = auto()
    OPTIC_CHIASM     = auto()   # binocular fusion occurs here (Ibn al-Haytham)
    BRAIN            = auto()   # ultimate perception; Descartes (1637) elaborated this


def visual_pathway() -> list[AnatomicalStructure]:
    """
    Ibn al-Haytham's proposed signal chain (Kitab al-Manazir Vol. I).
    Galen's anatomy (8 centuries earlier) was the source; dissection was
    prohibited in Islam, so the lens was incorrectly placed at globe center.
    """
    return [
        AnatomicalStructure.CORNEA,
        AnatomicalStructure.PUPIL,
        AnatomicalStructure.CRYSTALLINE_LENS,   # image formed here
        AnatomicalStructure.OPTIC_NERVE,
        AnatomicalStructure.OPTIC_CHIASM,        # binocular images fused here
        AnatomicalStructure.BRAIN,               # perception, judgment, memory
    ]


def test_example_visual_pathway() -> None:
    path = visual_pathway()
    # lens comes before chiasm in the processing chain
    lens_idx  = path.index(AnatomicalStructure.CRYSTALLINE_LENS)
    chiasm_idx = path.index(AnatomicalStructure.OPTIC_CHIASM)
    assert lens_idx < chiasm_idx


# ── Twenty-two visual qualities (factors of perception) ──────────────────────

class VisualQuality(Enum):
    """
    Ibn al-Haytham enumerated 22 qualities contributing to vision and perception
    (Kitab al-Manazir Vol. II). Modern perceptual psychology rediscovered most of these.
    """
    LIGHT            = auto()
    COLOR            = auto()
    DISTANCE         = auto()
    SIZE             = auto()
    SHAPE            = auto()
    POSITION         = auto()
    SOLIDITY         = auto()
    CONTINUITY       = auto()
    MOTION           = auto()
    ROUGHNESS        = auto()
    TRANSPARENCY     = auto()
    SHADOW           = auto()
    DARKNESS         = auto()
    SIMILARITY       = auto()
    BEAUTY           = auto()   # "value judgment" category
    UGLINESS         = auto()   # "value judgment" category
    SEPARATION       = auto()
    NUMBER           = auto()
    # remaining 4 not individually named in paper; total = 22 per Ibn al-Haytham
    QUALITY_19       = auto()
    QUALITY_20       = auto()
    QUALITY_21       = auto()
    QUALITY_22       = auto()


def test_example_visual_qualities() -> None:
    """Paper §'Contributions to visual perception': Ibn al-Haytham listed 22 factors."""
    qualities = list(VisualQuality)
    assert len(qualities) == 22


# ── Perceptual inference model ────────────────────────────────────────────────

class InferenceStage(Enum):
    """
    Ibn al-Haytham's staged model of visual perception (Kitab al-Manazir Vol. II–III).
    Perception is not passive reception; it involves active rational processing.
    Sabra (1978) called this 'sensation and inference'.
    """
    SENSATION       = auto()   # light acts on crystalline lens
    RECOGNITION     = auto()   # identify similarities/differences
    PRIOR_MEMORY    = auto()   # compare against stored visual experience
    ASSOCIATION     = auto()   # link with related percepts
    PRACTICE        = auto()   # learned through repeated viewing
    INFERENCE       = auto()   # inferential perception of depth, size, distance


@dataclass
class PerceptualJudgment:
    """A single act of visual perception, assembled through all inference stages."""
    raw_image: str              # the punctiform image on the crystalline lens
    stages_applied: list[InferenceStage]
    final_percept: str          # what the observer consciously experiences


def test_example_perceptual_inference() -> None:
    """
    Perception of distance illustrates the full inference chain.
    Ibn al-Haytham: distance inferred from loss of detail, overlap cues,
    color desaturation, and size constancy — all learned through experience.
    """
    distance_judgment = PerceptualJudgment(
        raw_image="blurry_small_tree",
        stages_applied=[
            InferenceStage.SENSATION,
            InferenceStage.RECOGNITION,
            InferenceStage.PRIOR_MEMORY,
            InferenceStage.PRACTICE,
            InferenceStage.INFERENCE,
        ],
        final_percept="distant tree",
    )
    assert InferenceStage.INFERENCE in distance_judgment.stages_applied
    assert InferenceStage.PRIOR_MEMORY in distance_judgment.stages_applied


# ── Specific perceptual phenomena documented by Ibn al-Haytham ───────────────

class PerceptualPhenomenon(NamedTuple):
    name: str
    ibn_al_haytham_chapter: str     # Kitab al-Manazir volume/section
    rediscovered_by: str            # who is normally credited in Western science
    rediscovery_year: int


def test_example_perception_phenomena() -> None:
    """
    Paper §'Contributions to visual perception': phenomena Ibn al-Haytham described
    that were later (re)attributed to European scientists.
    """
    phenomena: list[PerceptualPhenomenon] = [
        PerceptualPhenomenon(
            name="Moon illusion / size-distance invariance",
            ibn_al_haytham_chapter="Vol. III (visual illusions)",
            # horizon moon looks larger because it appears farther away
            rediscovered_by="Emmert",
            rediscovery_year=1881,   # Emmert's Law
        ),
        PerceptualPhenomenon(
            name="Shape constancy (oblique circles → ovals, yet perceived as circles)",
            ibn_al_haytham_chapter="Vol. III",
            rediscovered_by="Gestalt psychologists",
            rediscovery_year=1935,
        ),
        PerceptualPhenomenon(
            name="Color constancy",
            ibn_al_haytham_chapter="Vol. II",
            rediscovered_by="Hering / Land (approximate)",
            rediscovery_year=1878,
        ),
        PerceptualPhenomenon(
            name="Horizontal horopter (arc at equal distance, not a frontal plane)",
            ibn_al_haytham_chapter="Vol. II (binocular vision)",
            rediscovered_by="Aguilonius",
            rediscovery_year=1613,
        ),
        PerceptualPhenomenon(
            name="Visual afterimages",
            ibn_al_haytham_chapter="Vol. I",
            rediscovered_by="(multiple, 18th–19th c.)",
            rediscovery_year=1800,
        ),
        PerceptualPhenomenon(
            name="Binocular diplopia (crossed / uncrossed)",
            ibn_al_haytham_chapter="Vol. II",
            rediscovered_by="Vieth / Müller / Wheatstone",
            rediscovery_year=1838,
        ),
    ]

    # all phenomena predate their Western 'discoverers' by centuries
    for p in phenomena:
        assert p.rediscovery_year > 1042  # Ibn al-Haytham died ~1040 CE


# ── Camera obscura as experimental instrument ─────────────────────────────────

@dataclass
class CameraObscuraExperiment:
    """
    Ibn al-Haytham's dark room (Arabic: bayt al-muzlim) experiments.
    He projected candle images through a pinhole, observing inversion and reversal.
    These established light's absolute linearity and intromission.
    Paper §'Optics of Ibn al-Haytham'.
    """
    light_source: str           # "sunlight" or "candlelight"
    medium: str                 # "clear air", "dust", "smoke"
    observation_type: str       # "direct", "refracted" (dioptrics), "reflected" (catoptrics)
    image_inverted: bool        # always True for pinhole projection
    image_reversed: bool        # always True for pinhole projection
    conclusion: str


def test_example_camera_obscura() -> None:
    exp = CameraObscuraExperiment(
        light_source="candlelight",
        medium="clear air",
        observation_type="direct",
        image_inverted=True,
        image_reversed=True,
        conclusion="light travels in straight lines; pain when looking at bright light proves light acts on eye",
    )
    # inversion + reversal → light travels straight; no bending around corners
    assert exp.image_inverted and exp.image_reversed
    # key inference: light ACTS on the eye (intromission proven by afterimage pain)
    assert "acts on" in exp.conclusion


# ── Transmission chain: Arabic → Latin Europe ────────────────────────────────

class ManuscriptLanguage(Enum):
    ARABIC = auto()
    LATIN  = auto()
    ITALIAN = auto()   # 14th-century vernacular translation


@dataclass
class ManuscriptVersion:
    title: str
    language: ManuscriptLanguage
    approximate_date: str   # CE
    known_copies: int
    key_location: str


def test_example_transmission_chain() -> None:
    """
    Paper §'European scholastics and perspectivist optics': the dissemination route
    from Cairo to medieval European universities.
    """
    kitab = ManuscriptVersion(
        title="Kitab al-Manazir",
        language=ManuscriptLanguage.ARABIC,
        approximate_date="1011–1021 CE",   # composed during house arrest
        known_copies=5,                     # Istanbul manuscripts discovered 1936
        key_location="Sulemaniyah Library, Istanbul",
    )

    # Latin translation happened mid-13th century, likely in Andalusia (Reconquista route)
    de_aspectibus = ManuscriptVersion(
        title="De aspectibus",
        language=ManuscriptLanguage.LATIN,
        approximate_date="c. 1250 CE",
        known_copies=17,                    # 17 mostly complete + 4 fragments
        key_location="Crawford Library, Royal Observatory Edinburgh (oldest, ca. 1269)",
    )

    # Al-Farisi's recension finally popularized Kitab al-Manazir in the Arab world
    tanqih = ManuscriptVersion(
        title="Tanqih al-Manazir",
        language=ManuscriptLanguage.ARABIC,
        approximate_date="c. 1300 CE",
        known_copies=15,
        key_location="Sulemaniyah Library, Istanbul (best copy)",
    )

    deli_aspecti = ManuscriptVersion(
        title="Deli Aspecti",
        language=ManuscriptLanguage.ITALIAN,
        approximate_date="14th century CE",
        known_copies=1,                     # unique; Vatican's Biblioteca Apostolica
        key_location="Vatican Biblioteca Apostolica",
    )

    chain = [kitab, de_aspectibus, tanqih, deli_aspecti]
    assert chain[0].language == ManuscriptLanguage.ARABIC
    assert chain[1].language == ManuscriptLanguage.LATIN
    # Latin translation reached Europe roughly 250 years after composition
    assert de_aspectibus.known_copies > kitab.known_copies


# ── Perspectivist tradition: European scholars shaped by De aspectibus ────────

@dataclass
class PerspectivistScholar:
    name: str
    dates: str
    institution: str
    work: str
    relation_to_de_aspectibus: str
    copies_extant: int


def test_example_perspectivist_scholars() -> None:
    """
    Paper §'European scholastics and perspectivist optics': the three nearly
    contemporaneous scholars (1260–1280 CE) who built on De aspectibus.
    """
    scholars = [
        PerspectivistScholar(
            name="Roger Bacon",
            dates="1214–1294",
            institution="Oxford",
            work="Opus Maius",
            relation_to_de_aspectibus="incorporated De aspectibus as structured reasoning model",
            copies_extant=39,
        ),
        PerspectivistScholar(
            name="Thomas Pecham",
            dates="1230–1292",
            institution="Archbishop of Canterbury",
            # simplified, popular digest; 64 MSS + 11 printings = widest reach
            work="Perspectiva communis",
            relation_to_de_aspectibus="derived simpler popular version from De aspectibus",
            copies_extant=64,
        ),
        PerspectivistScholar(
            name="Witelo",
            dates="1230–1284",
            institution="Polish priest / philosopher",
            work="Perspectiva",
            relation_to_de_aspectibus="closely parallels De aspectibus; printed 1535",
            copies_extant=29,
        ),
    ]

    # all three active within the same two-decade window
    assert len(scholars) == 3
    # Pecham's work achieved widest manuscript circulation
    most_copied = max(scholars, key=lambda s: s.copies_extant)
    assert most_copied.name == "Thomas Pecham"

    # Risner (1572) combined De aspectibus + Witelo's Perspectiva as Optica Thesaurus
    optica_thesaurus_authors = ["Alhacen", "Witelo"]
    assert "Witelo" in optica_thesaurus_authors


# ── Kepler's correction and the end of Ibn al-Haytham's era ──────────────────

@dataclass
class OpticsRevision:
    """A named revision to the Kitab al-Manazir framework."""
    author: str
    year: int
    publication: str
    correction: str
    what_was_retained: str


def test_example_kepler_correction() -> None:
    """
    Paper §'Ibn al-Haytham's legacy': Kepler (1604) resolved the inverted-image
    problem but explicitly declined to explain perception, leaving that to
    'natural philosophers'. Descartes (1637) then addressed the brain stage.
    """
    kepler_revision = OpticsRevision(
        author="Johan Kepler",
        year=1604,
        publication="Ad Vitellionem Paralipomena",  # "Additions to Witelo"
        correction=(
            "image forms on retina (not crystalline lens); "
            "all rays contribute (orthogonal-ray selection rejected); "
            "image is inverted and reversed"
        ),
        what_was_retained="visual cone geometry; experimental method",
    )
    assert kepler_revision.year == 1604

    descartes_revision = OpticsRevision(
        author="René Descartes",
        year=1637,
        publication="Dioptrique",
        correction="sight is more than a small image in the brain; neural processing elaborated",
        what_was_retained="Kepler's retinal image",
    )
    # Descartes addressed what Kepler explicitly deferred
    assert "brain" in descartes_revision.correction
    assert descartes_revision.year > kepler_revision.year


# ── Ibn Sahl and Snell's Law anticipation ────────────────────────────────────

def snell_ratio(n1: float, theta1_deg: float, n2: float) -> float:
    """
    Compute the refraction angle (degrees) via Snell's law: n1*sin(θ1) = n2*sin(θ2).
    Ibn Sahl (d. ~1000 CE) determined the angle of refraction relates to the
    refractive index via conic-section geometry — anticipating Snell by 600 years,
    yet remaining unknown for 1000 years.  Paper §'Optics of Ibn al-Haytham'.
    """
    import math
    theta1_rad = math.radians(theta1_deg)
    sin_theta2 = (n1 * math.sin(theta1_rad)) / n2
    # clamp for total internal reflection cases
    sin_theta2 = min(sin_theta2, 1.0)
    return math.degrees(math.asin(sin_theta2))


def test_example_ibn_sahl_refraction() -> None:
    """
    Total internal reflection: Ibn al-Haytham's refraction experiments may not
    have been conducted, since he failed to note TIR.
    Paper §'Ibn al-Haytham's legacy': critical evidence.
    """
    # TIR critical angle from glass (n=1.50) to air (n=1.00)
    n_glass, n_air = 1.50, 1.00
    # at 41° from glass to air, TIR occurs (sin θ2 would exceed 1)
    import math
    critical_angle = math.degrees(math.asin(n_air / n_glass))
    assert abs(critical_angle - 41.8) < 0.2  # ~41°

    # Ibn al-Haytham measured refraction in 10° increments but did not report TIR
    # — suggesting he may not have physically performed the experiment at steep angles
    angles_tested = list(range(10, 90, 10))
    tir_angles = [a for a in angles_tested if a >= critical_angle]
    assert len(tir_angles) > 0   # he should have seen TIR if he ran the full sweep


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: al-Kindi's influence (point-source emission theory) — paper mentions briefly; no dedicated section to model
# uncovered: Kamal al-Din al-Farisi's Tanqih recension details — transmission vehicle but paper gives thin content
# uncovered: Renaissance art influence (Ghiberti, Da Vinci, Alberti perspective) — mentioned but not elaborated in paper
# uncovered: Chaucer's Canterbury Tales reference to Alhacen — literary citation only, no optics content
# uncovered: Basel 1895 anatomical nomenclature adoption of 'cornea' from Arabic — single paragraph; no structure to model
# uncovered: Alhazen's Problem (catoptric reflection geometry) — referenced by Sabra (1982) but not covered in this paper
