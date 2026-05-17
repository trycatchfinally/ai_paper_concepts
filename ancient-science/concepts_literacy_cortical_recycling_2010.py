"""
Dehaene et al. (2010) — "How Learning to Read Changes the Cortical Networks for Vision and Language"
Science 330(6009), 1359–1364. DOI: 10.1126/science.1194140

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""
from __future__ import annotations
# fmt: off

import numpy as np
from numpy.typing import NDArray


# ── Participant groups (§ "Populations studied") ──────────────────────────────
# Six groups ordered by reading fluency (pseudowords/min).
# The paper uses linear regression across all 63 participants rather than
# discrete group comparisons wherever possible.

GROUPS: list[str] = [
    "ILB",   # Brazilian illiterates            — no schooling, no reading
    "EXP",   # Portuguese ex-illiterates        — no schooling, adult literacy
    "EXB",   # Brazilian ex-illiterates         — no schooling, adult literacy
    "LB2",   # Low-SES Brazilian literates      — childhood schooling, matched SES
    "LP",    # Portuguese literates             — childhood schooling
    "LB1",   # Brazilian literates (high SES)   — childhood schooling
]

# Reading speed (pseudowords/min) — approximate medians inferred from Fig. 1
READING_SPEED_APPROX: NDArray[np.float64] = np.array(
    [0.0, 12.0, 18.0, 55.0, 70.0, 80.0], dtype=np.float64
)


def literacy_score(group_index: int) -> float:
    """Return approximate reading speed for a group.

    The paper quantifies 'literacy' as a continuous variable (stimuli read per
    minute) rather than a binary schooled/unschooled flag.  This continuous
    measure is used as the regressor in whole-brain fMRI linear regressions
    (§ "Populations studied").
    """
    return float(READING_SPEED_APPROX[group_index])


# ── VWFA response model (§ "The visual word form area") ──────────────────────
# The Visual Word Form Area (VWFA) sits at roughly MNI [-44, -56, -14] in left
# fusiform / occipito-temporal cortex.  Literacy increases both the *strength*
# (BOLD amplitude) and *selectivity* (strings > other categories) of VWFA
# responses.  r² = 46.5 % of variance in VWFA activation explained by reading
# performance (§ "The visual word form area").

def vwfa_activation(
    reading_speed: float,
    stimulus: str,
) -> float:
    """Toy linear model of VWFA BOLD signal as a function of literacy.

    Parameters
    ----------
    reading_speed:
        Pseudowords per minute — the continuous literacy regressor used
        throughout the paper.
    stimulus:
        One of 'strings', 'false_fonts', 'faces', 'houses', 'tools',
        'checkers'.  Strings gain the most; faces and checkers decrease
        slightly (§ "Competition with other visual categories").

    Returns
    -------
    Arbitrary BOLD units relative to rest (illustrative, not exact).
    """
    # Baseline response (illiterate level) per category
    baselines: dict[str, float] = {
        "strings":     0.20,
        "false_fonts": 0.18,
        "faces":       0.55,   # faces already processed well before literacy
        "houses":      0.40,
        "tools":       0.35,
        "checkers":    0.30,
    }
    # How much each category's VWFA response changes per 10 pseudowords/min
    # Positive = increases with literacy; negative = decreases (competition)
    slopes: dict[str, float] = {
        "strings":     +0.050,   # strongest positive modulation (Fig. 3A)
        "false_fonts": +0.010,
        "faces":       -0.008,   # cortical recycling competition (§ "Competition")
        "houses":      -0.003,
        "tools":       -0.003,
        "checkers":    -0.012,   # significant decrease (p=0.013)
    }
    base = baselines.get(stimulus, 0.25)
    slope = slopes.get(stimulus, 0.0)
    return base + slope * (reading_speed / 10.0)


def vwfa_selectivity_index(reading_speed: float) -> float:
    """Selectivity of VWFA for written strings over false fonts.

    Literacy increases *selectivity* (strings relative to false fonts)
    significantly (p=0.001), beyond simply boosting overall amplitude.
    This reflects genuine orthographic tuning, not generic visual amplification
    (§ "The visual word form area", individual analysis).
    """
    strings_response   = vwfa_activation(reading_speed, "strings")
    false_font_response = vwfa_activation(reading_speed, "false_fonts")
    return strings_response - false_font_response


# ── Cortical recycling: competition model (§ "Competition") ──────────────────
# The 'neuronal recycling' hypothesis (Dehaene & Cohen 2007) predicts that
# reading, being too recent a cultural invention (~5,400 years) to have
# dedicated neural machinery, must 'recycle' cortical space evolved for other
# purposes — primarily face and object recognition in ventral visual cortex.

def cortical_recycling_competition(
    reading_speed: float,
    category: str,
    annulus_radius: int = 0,
) -> float:
    """Model competition between orthography and other categories in VWFA.

    Key finding: competition does not reduce *peak* face responses but shrinks
    their *surround* — the annular region expanding from each category's
    preferred site.  Competition is significant at annuli of radius 6–8 voxels
    but absent at radius 0–4 (§ "Competition", annular analysis).

    Parameters
    ----------
    reading_speed:
        Literacy regressor (pseudowords/min).
    category:
        Visual category competing with orthography.
    annulus_radius:
        Voxel radius from the category peak; 0 = peak itself.
    """
    # Annular competition emerges only in the surround (radius >= 6)
    surround_threshold = 6
    if annulus_radius < surround_threshold:
        # Peak responses are *not* reduced — only the surround is
        base = vwfa_activation(reading_speed=0.0, stimulus=category)
        return base  # flat: unaffected by literacy at peak

    # In the surround, activation decreases with reading performance
    surround_slope: dict[str, float] = {
        "faces":  -0.010,
        "houses": -0.006,
        "tools":  -0.005,
    }
    slope = surround_slope.get(category, -0.004)
    base = vwfa_activation(reading_speed=0.0, stimulus=category)
    return base + slope * (reading_speed / 10.0)


# ── V1 retinotopic refinement (§ "Positive effects … visual organization") ──
# Literacy reshapes *primary visual cortex* (V1): the response to horizontal
# checkerboards increases relative to vertical, lateralized to left V1.
# Roman-alphabet reading runs left-to-right, so horizontal foveal strips are
# the practiced input geometry.  This is perceptual learning propagating all
# the way to retinotopic cortex.

def v1_orientation_bias(reading_speed: float, orientation: str) -> float:
    """BOLD signal in V1 for horizontal vs. vertical checkerboards.

    Both sites (~±12, -88, 2) showed the effect, with left V1 showing a
    significantly greater asymmetry (§ "Positive effects … visual organization").

    Parameters
    ----------
    orientation: 'horizontal' | 'vertical'
    """
    base: dict[str, float] = {"horizontal": 0.30, "vertical": 0.30}
    # Only horizontal responses scale with literacy; vertical do not
    slope: dict[str, float] = {"horizontal": +0.008, "vertical": 0.0}
    return base[orientation] + slope[orientation] * (reading_speed / 10.0)


def v1_horizontal_preference(reading_speed: float) -> float:
    """Difference score: horizontal − vertical in V1.

    Captures the trained-orientation advantage that literacy installs even at
    the earliest cortical visual stage (§ "Positive effects").
    """
    return (
        v1_orientation_bias(reading_speed, "horizontal")
        - v1_orientation_bias(reading_speed, "vertical")
    )


# ── Planum temporale: phonological amplification (§ "Enhanced responses") ────
# Literacy roughly *doubles* planum temporale (PT) activation to spoken
# language.  The PT sits posterior to Heschl's gyrus and handles phonological
# coding of speech.  Reading acquisition forces phonemic awareness, which in
# turn reshapes how the auditory cortex processes the speech stream.

def planum_temporale_activation(reading_speed: float) -> float:
    """BOLD signal in planum temporale to spoken sentences / pseudowords.

    Effect replicated in independent auditory lexical decision runs:
    r² = 0.20 for words, r² = 0.18 for pseudowords (§ "Enhanced responses").
    """
    # Approximately doubles from 0 pseudowords/min (illiterate) to 80/min
    illiterate_level = 0.25
    literate_level   = 0.50
    normalized = reading_speed / 80.0   # 80 ≈ max fluent reading speed
    return illiterate_level + normalized * (literate_level - illiterate_level)


# ── Top-down VWFA activation from speech (§ "Enhanced responses") ────────────
# In literate participants, hearing spoken words *activates the VWFA* even
# when no written input is present (auditory lexical decision task).  This
# top-down orthographic recruitment is absent in illiterates and scales with
# reading performance (p=0.005).  It co-localizes with the visual VWFA
# response to written strings (r = +0.46 cross-modal correlation).

def top_down_vwfa_from_speech(reading_speed: float) -> float:
    """VWFA BOLD signal during spoken word processing (auditory lexical decision).

    The VWFA can be driven in a top-down manner by orthographic memory even
    when the input is auditory — but only if the participant can read
    (§ "Enhanced responses to spoken language").
    """
    if reading_speed < 5.0:
        return 0.0   # illiterates show no activation at this site
    # Rises steeply with any reading skill, then plateaus — consistent with
    # the paper's finding that ex-illiterates with modest skills already
    # show the effect in all literate groups.
    return 0.15 + 0.003 * min(reading_speed, 60.0)


# ── Adult vs. childhood literacy (§ "Effects of early schooling") ────────────
# The critical between-subjects comparison: ex-illiterates (EXB) vs. low-SES
# literates (LB2) differ only in whether reading was acquired in childhood.
# Almost all fMRI effects appear in both groups — adult education suffices.
# Two exceptions (§ "Effects of early schooling"):
#   1. Face-VWFA competition is stronger for childhood-schooled participants
#      (malleable visual maps during development).
#   2. Left premotor (Exner's area / handwriting gestures) increases only with
#      childhood schooling.

CHILDHOOD_EXCLUSIVE_EFFECTS: list[str] = [
    "face_competition_in_VWFA",        # competitive displacement strongest in childhood
    "left_premotor_handwriting_code",  # Exner's writing center — gesture automaticity
]

ADULT_LITERACY_EFFECTS: list[str] = [
    "VWFA_letter_string_enhancement",
    "written_sentences_activate_spoken_language_network",
    "right_occipital_general_visual_increase",
    "V1_horizontal_checkerboard_bias",
    "planum_temporale_phonological_amplification",
    "top_down_VWFA_activation_from_speech",
]


def acquired_in_adulthood(effect: str) -> bool:
    """Return True if an effect is present even when reading was learned as an adult.

    Operationalizes Table S2 from the paper: 'yes' for all adult-literacy
    effects, 'no' for the two childhood-exclusive effects.
    """
    return effect in ADULT_LITERACY_EFFECTS


# ── Ex-illiterate broader network (§ "VWFA", nonmonotonic effects) ────────────
# Ex-illiterates recruit a *wider and more bilateral* ventral network than
# fluent adult literates.  This mirrors developmental trajectories in children:
# early readers use bilateral fusiform; expertise progressively restricts
# activation to left VWFA.  The same restriction happens (more slowly)
# in adult learners.

def network_breadth(reading_speed: float) -> str:
    """Qualitative characterization of the reading network used.

    Corresponds to bilateral fusiform + parietal engagement seen in EXB
    group during sentence reading (bilateral mesial fusiform at ±36, -55, -1;
    right posterior parietal at 24, -62, 38) — § "VWFA", nonmonotonic section.
    """
    if reading_speed < 5.0:
        return "minimal_visual_network"      # illiterate: no orthographic processing
    if reading_speed < 40.0:
        return "broad_bilateral_network"     # ex-illiterate: effortful, distributed
    return "focal_left_VWFA_network"         # literate: efficient, lateralized


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_example_vwfa_increases_with_literacy() -> None:
    illiterate  = vwfa_activation(reading_speed=0.0,  stimulus="strings")
    literate    = vwfa_activation(reading_speed=80.0, stimulus="strings")
    assert literate > illiterate, (
        "VWFA response to letter strings must increase with reading performance"
    )

def test_example_face_competition_in_vwfa() -> None:
    # Face responses in VWFA decrease as reading expertise grows
    illiterate_faces = vwfa_activation(reading_speed=0.0,  stimulus="faces")
    literate_faces   = vwfa_activation(reading_speed=80.0, stimulus="faces")
    assert literate_faces < illiterate_faces, (
        "Cortical recycling predicts reduced face activation in VWFA with literacy"
    )

def test_example_selectivity_grows_with_literacy() -> None:
    low  = vwfa_selectivity_index(reading_speed=0.0)
    high = vwfa_selectivity_index(reading_speed=80.0)
    assert high > low, (
        "VWFA selectivity for strings over false fonts should increase with literacy"
    )

def test_example_peak_face_response_preserved() -> None:
    # Competition occurs in the surround, not at the face-peak itself (annulus 0)
    for speed in [0.0, 40.0, 80.0]:
        r = cortical_recycling_competition(speed, "faces", annulus_radius=0)
    assert r > 0.0, "Peak face response must remain positive regardless of literacy"

def test_example_surround_face_response_decreases() -> None:
    surround_illit   = cortical_recycling_competition(0.0,  "faces", annulus_radius=8)
    surround_literate = cortical_recycling_competition(80.0, "faces", annulus_radius=8)
    assert surround_literate < surround_illit, (
        "Annular face response should shrink with literacy (surround competition)"
    )

def test_example_v1_horizontal_bias() -> None:
    bias_illit   = v1_horizontal_preference(reading_speed=0.0)
    bias_literate = v1_horizontal_preference(reading_speed=80.0)
    assert bias_literate > bias_illit, (
        "Literates should show stronger horizontal-over-vertical preference in V1"
    )

def test_example_pt_doubles_with_literacy() -> None:
    pt_illit   = planum_temporale_activation(reading_speed=0.0)
    pt_literate = planum_temporale_activation(reading_speed=80.0)
    assert pt_literate / pt_illit >= 1.9, (
        "Planum temporale activation should approximately double from illiterate to literate"
    )

def test_example_top_down_vwfa_absent_in_illiterates() -> None:
    assert top_down_vwfa_from_speech(reading_speed=0.0) == 0.0, (
        "Illiterates should show no top-down VWFA activation from spoken words"
    )

def test_example_adult_literacy_effects_present() -> None:
    for effect in ADULT_LITERACY_EFFECTS:
        assert acquired_in_adulthood(effect), f"{effect} should be present in ex-illiterates"

def test_example_childhood_effects_not_in_adult_set() -> None:
    for effect in CHILDHOOD_EXCLUSIVE_EFFECTS:
        assert not acquired_in_adulthood(effect), (
            f"{effect} should require childhood schooling"
        )

def test_example_network_breadth_ordering() -> None:
    assert network_breadth(0.0)  == "minimal_visual_network"
    assert network_breadth(20.0) == "broad_bilateral_network"
    assert network_breadth(80.0) == "focal_left_VWFA_network"

def test_example_literacy_score_ordering() -> None:
    scores = [literacy_score(i) for i in range(len(GROUPS))]
    assert scores == sorted(scores), "Groups must be ordered from least to most literate"


# ── Uncovered ──────────────────────────────────────────────────────────────────
# uncovered: whole-brain SPM statistical maps — require NIfTI/neuroimaging libraries beyond numpy
# uncovered: fMRI hemodynamic response modeling — HRF convolution requires scipy/nilearn
# uncovered: false discovery rate (FDR) cluster correction — full spatial statistics infrastructure
# uncovered: individual-subject peak-localization analysis (10mm search sphere) — per-subject imaging data not available
# uncovered: SES-matched subgroup regression (ILB < LB2) — requires raw participant data
# uncovered: cross-modal VWFA correlation (r = +0.46 between visual and auditory runs) — requires paired imaging data
