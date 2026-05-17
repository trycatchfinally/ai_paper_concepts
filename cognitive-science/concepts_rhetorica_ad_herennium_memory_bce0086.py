"""
Unknown Author (c. 86–82 BCE) — "Rhetorica ad Herennium, Book III"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.

Book III of the Rhetorica ad Herennium is the earliest surviving systematic treatment
of artificial memory. It covers Arrangement (dispositio), Delivery (pronuntiatio),
and Memory (memoria). The memory section (§§28–40) is the locus classicus for the
method of loci: memorizing content by placing vivid images into imagined spatial
backgrounds and traversing them in sequence.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ── The Five Parts of Rhetoric ────────────────────────────────────────────────
# §1: Book III covers Arrangement, Delivery, and Memory; Style is deferred to IV.

class RhetoricalPart(Enum):
    INVENTION  = auto()   # inventio  — finding arguments (Books I–II)
    ARRANGEMENT = auto()  # dispositio — ordering arguments (§§16–18)
    DELIVERY   = auto()   # pronuntiatio — voice + gesture (§§19–27)
    MEMORY     = auto()   # memoria — artificial memory system (§§28–40)
    STYLE      = auto()   # elocutio — figures of speech (Book IV)


# ── Deliberative Speaking ─────────────────────────────────────────────────────
# §§2–9: deliberative (political) oratory aims at Advantage (utilitas).

class AdvantageKind(Enum):
    SECURITY = auto()   # salus — safety and self-preservation (§§3, 8)
    HONOUR   = auto()   # honestas — right conduct and praise (§§3, 8)


class SecurityMeans(Enum):
    MIGHT  = auto()   # vis — armies, fleets, arms (§3)
    CRAFT  = auto()   # dolus — money, dissimulation, speed; called "Strategy" in speeches (§8)


class CardinalVirtue(Enum):
    WISDOM     = auto()   # prudentia — judicious distinction of good and bad (§3)
    JUSTICE    = auto()   # iustitia — equity, giving each its due (§3)
    COURAGE    = auto()   # fortitudo — reaching for great things, enduring hardship (§3)
    TEMPERANCE = auto()   # temperantia — self-control moderating desire (§3)


@dataclass
class HonourableGoal:
    """Paper: honestas divided into Right and Praiseworthy (§§3, 7)."""
    right: list[CardinalVirtue]              # rectum — actions in accord with virtue and duty
    praiseworthy: bool = True                # laus — produces honourable remembrance at the time and after


# ── Epideictic Speaking ───────────────────────────────────────────────────────
# §§10–15: praise (laus) and censure (vituperatio); contraries are systematic.

class PraiseCategory(Enum):
    EXTERNAL_CIRCUMSTANCES = auto()  # fortuna — descent, wealth, power, friendships (§10)
    PHYSICAL_ATTRIBUTES    = auto()  # corporis bona — agility, strength, beauty, health (§10)
    QUALITIES_OF_CHARACTER = auto()  # animi bona — the four cardinal virtues (§10)


@dataclass
class EpideixisSubject:
    """Structured attributes of a person suitable for praise or censure (§§10–15)."""
    external:  list[str]         # descent, education, wealth, titles, citizenship, friendships
    physical:  list[str]         # agility, strength, beauty, health
    character: list[CardinalVirtue]   # always the same four virtues or their contraries


# ── Arrangement ───────────────────────────────────────────────────────────────
# §§16–18: two kinds of dispositio.

class ArrangementKind(Enum):
    RULE_BASED     = auto()   # follows prescribed order: Intro → Facts → Division → Proof → Refutation → Conclusion
    CIRCUMSTANTIAL = auto()   # departs from rule-based order when the cause demands it (§17)


@dataclass
class SpeechPart:
    name: str
    required: bool = True

# Canonical rule-based arrangement (§16, cross-referencing Book I)
CANONICAL_PARTS: list[SpeechPart] = [
    SpeechPart("Introduction"),       # exordium
    SpeechPart("Statement of Facts"), # narratio
    SpeechPart("Division"),           # divisio
    SpeechPart("Proof"),              # confirmatio
    SpeechPart("Refutation"),         # confutatio
    SpeechPart("Conclusion"),         # conclusio
]

# Argument arrangement rule: strongest arguments at beginning and end (§18)
# Paper: "like the arraying of soldiers in battle"
def arrange_arguments(args: list[str], strengths: list[int]) -> list[str]:
    """Place strongest first and last; weak-but-cumulative arguments in the middle (§18)."""
    paired = sorted(zip(strengths, args), reverse=True)
    if len(paired) <= 2:
        return [a for _, a in paired]
    top     = [paired[0]]
    middle  = list(reversed(paired[2:]))   # weak ones grouped in center
    last    = [paired[1]]
    return [a for _, a in top + middle + last]


# ── Delivery: Voice Quality ───────────────────────────────────────────────────
# §§19–25: pronuntiatio consists of voice quality (vox) and physical movement (motus corporis).

@dataclass
class VoiceQuality:
    """Paper: three aspects of voice, each with distinct origins (§20)."""
    volume:    str   # "primarily the gift of nature"; cultivation conserves it
    stability: str   # "primarily gained by cultivation"; declamation conserves it
    flexibility: str # "achieved by declamatory exercise"; the most rhetorical aspect


class ConversationalSubtone(Enum):
    DIGNIFIED   = auto()   # sermo gravis — impressiveness, vocal restraint (§23)
    EXPLICATIVE = auto()   # sermo explanans — thin voice, frequent pauses (§23)
    NARRATIVE   = auto()   # sermo narrativus — varied intonation, tempo matches action (§23, 24)
    FACETIOUS   = auto()   # sermo iocans — gentle quiver, slight smile, gentlemanly jest (§24)


class DebateSubtone(Enum):
    SUSTAINED = auto()   # contentio continua — full voice, unbroken, rapid (§24)
    BROKEN    = auto()   # contentio abscissa — short intermittent pauses, sharp exclamation (§24)


class AmplificationSubtone(Enum):
    HORTATORY = auto()   # conquestio (inciting to indignation) — thin voice, fast, even (§24)
    PATHETIC  = auto()   # conquestio (moving to pity) — restrained voice, deep, long pauses (§24)


class VoiceTone(Enum):
    CONVERSATIONAL = auto()   # sermo — relaxed, closest to daily speech (§23)
    DEBATE         = auto()   # contentio — energetic, proof and refutation (§23)
    AMPLIFICATION  = auto()   # amplificatio — arouses wrath or pity (§23)


@dataclass
class ToneDelivery:
    """Pairing of each of the eight subtones with its prescribed vocal and gestural technique."""
    tone:     VoiceTone
    subtone:  ConversationalSubtone | DebateSubtone | AmplificationSubtone
    voice_notes: str     # prescribed quality
    gesture_notes: str   # prescribed physical movement (§§26–27)


# ── Delivery: Physical Movement ───────────────────────────────────────────────
# §§26–27: motus corporis — gesture and facial expression mirror the eight subtones.
# Rule: physical movement corresponds one-to-one with the vocal tone divisions (§26).
# "Good delivery ensures that what the orator is saying seems to come from his heart." (§27)


# ── Artificial Memory: Core Architecture ─────────────────────────────────────
# §§28–40: the memoria artificialis system.

@dataclass
class Background:
    """
    Paper: locus — "a scene naturally or artificially set off on a small scale,
    complete and conspicuous, so that we can grasp it easily by the natural memory" (§29).
    Examples: a house, intercolumnar space, recess, arch.
    Analogy: backgrounds are like wax tablets; images are like letters (§30).
    """
    index:       int             # position in the ordered sequence; sequence is bidirectional (§31)
    description: str             # what the space looks like
    marker:      Optional[str] = None   # every fifth locus gets a landmark — e.g. golden hand at 5,
                                        # acquaintance named Decimus at 10 (§31)

    # Design constraints from §§31–32:
    # - Deserted rather than populous (crowds blur the images)
    # - Distinct from neighbours in form and nature (similarity causes confusion)
    # - Moderate in size (too large = vague images; too small = cannot hold arrangement)
    # - Moderate brightness (too bright glitters; too dim obscures)
    # - Intervals between loci ~30 feet (inner eye, like outer eye, loses resolution at extremes)


@dataclass
class Image:
    """
    Paper: imago — "a figure, mark, or portrait of the object we wish to remember" (§29).
    Images are either of subject-matter (imagines rerum) or of words (imagines verborum) (§33).
    """
    content:       str             # what the image depicts
    image_kind:    "ImageKind"
    background:    Background      # the locus in which this image is placed
    striking_quality: Optional[str] = None   # what makes it memorable (see §37)


class ImageKind(Enum):
    SUBJECT_MATTER = auto()   # imagines rerum — one image records an entire argument or fact (§33)
    WORD           = auto()   # imagines verborum — each word or noun gets its own image (§33, 34)


@dataclass
class MemoryPalace:
    """
    The full artificial memory system: an ordered sequence of backgrounds,
    each holding one or more images. Traversal in either direction is intentional (§31).
    Paper calls this the "treasure-house of the ideas supplied by Invention" (§28).
    """
    backgrounds: list[Background] = field(default_factory=list)
    images:      list[Image]      = field(default_factory=list)

    def place_image(self, image: Image) -> None:
        """Commit an image to its assigned background (§34)."""
        self.images.append(image)

    def traverse(self, start_index: int, forward: bool = True) -> list[Image]:
        """
        Retrieve images by walking the sequence from any starting point (§§30–31).
        Paper: "like a great number of acquaintances standing in a certain order" —
        one can give names starting from any position, forward or backward (§31).
        """
        ordered = sorted(self.images, key=lambda im: im.background.index,
                         reverse=not forward)
        return [im for im in ordered if (
            (im.background.index >= start_index) if forward
            else (im.background.index <= start_index)
        )]


# ── Image Quality: What Makes an Image Memorable ─────────────────────────────
# §§35–37: striking, unusual, comic, or emotional images adhere longest.
# Theoretical grounding: nature attends to the novel and marvellous, ignores the ordinary (§36).
# "A sunrise is marvellous to no one because it occurs daily; but solar eclipses are a source
#  of wonder because they occur seldom." (§36)

@dataclass
class ImageQualityProfile:
    """
    Paper: §37 — attributes that make an image cling in memory.
    "Art imitates nature" — the principles of what strikes us in real life apply to invented images.
    """
    active:    bool   # image is doing something (not static)
    beautiful_or_ugly: bool  # exceptional beauty OR singular ugliness — avoid the bland
    crowned_or_adorned: bool  # purple cloak, crown — visually distinct
    disfigured:  bool   # stained with blood, mud, or red paint — form more striking
    comic:       bool   # laughable quality — ensures ready recall


def rate_memorability(profile: ImageQualityProfile) -> int:
    """Count how many striking qualities the image has (higher = more memorable)."""
    return sum([
        profile.active,
        profile.beautiful_or_ugly,
        profile.crowned_or_adorned,
        profile.disfigured,
        profile.comic,
    ])


# ── Natural vs. Artificial Memory ────────────────────────────────────────────
# §§28–29: the two kinds of memory.

class MemoryKind(Enum):
    NATURAL    = auto()   # memoria naturalis — "imbedded in our minds, born simultaneously with thought" (§28)
    ARTIFICIAL = auto()   # memoria artificialis — "strengthened by training and system of discipline" (§28)

# Key claim: neither is sufficient alone; they are mutually reinforcing (§29).
# Art strengthens nature; natural talent accelerates the discipline.
# "Science strives by the aid of innate ability, and nature by the aid of the rules of art." (§29)


# ── The Wax-Tablet Analogy ────────────────────────────────────────────────────
# §30: canonical analogy for the whole system.
#
#   backgrounds   ↔   wax tablets or papyrus
#   images        ↔   letters written on them
#   arrangement   ↔   the script (order of letters)
#   oral delivery ↔   reading the script aloud
#
# Corollary: images, like letters, are effaced without use; backgrounds, like wax tablets,
# must "abide" — they are the durable substrate (§31).


# ── Author's Critique of Prefabricated Image Lists ───────────────────────────
# §§38–39: the author rejects the Greek practice of providing stock image-to-word mappings.
# Three objections:
#   1. The infinite store of words makes a finite list inadequate ("how meagre is the value
#      these can have?")
#   2. It robs the student of initiative and personal search — a pedagogical harm.
#   3. Images are person-dependent: "one person is more struck by one likeness, and another
#      more by another." Personalization is essential.
# Preferred approach: teach the method of search, illustrate with one or two examples of each
# kind — not exhaustive catalogues (§39).

@dataclass
class ImageSearchMethod:
    """
    The correct instructional stance per §39: teach method, not catalogue.
    Analogy drawn to Introduction-writing: one teaches the method of finding introductions,
    not a thousand pre-written introductions.
    """
    method_description: str
    example_count: int = 2   # one or two illustrative examples per kind is enough


# ── Practice Regimen ──────────────────────────────────────────────────────────
# §40: theoretical knowledge is almost worthless without exercise (industria, cura, labor).
# - Equip as many backgrounds as possible, conforming to the rules.
# - Place images every day, as a daily exercise.
# - Nothing can divert us from wanting to memorize — the desire is constant.
# - Word-memorization (harder) trains the substrate for matter-memorization (the practical goal).


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_build_memory_palace() -> None:
    # Illustrates the core locus system: ordered backgrounds with landmark markers (§§30–31)
    palace = MemoryPalace()
    for i in range(1, 11):
        marker = "golden hand" if i == 5 else ("Decimus" if i == 10 else None)
        palace.backgrounds.append(Background(index=i, description=f"room_{i}", marker=marker))
    assert palace.backgrounds[4].marker == "golden hand"   # fifth background is marked
    assert palace.backgrounds[9].marker == "Decimus"       # tenth background is marked


def test_example_place_subject_matter_image() -> None:
    # §33–34: imagines rerum — one image records an entire fact (poisoning charge example)
    locus_1 = Background(index=1, description="atrium of defendant's house")
    # The author's example: defendant at bedside, holding cup (poison) + tablets (inheritance)
    # + ram's testicles on fourth finger (sounds like testes = witnesses in Latin)
    img = Image(
        content="defendant at bedside: cup in right hand, tablets in left, ram's testicles on fourth finger",
        image_kind=ImageKind.SUBJECT_MATTER,
        background=locus_1,
        striking_quality="bizarre combination encodes three distinct legal facts",
    )
    assert img.image_kind == ImageKind.SUBJECT_MATTER


def test_example_place_word_image() -> None:
    # §34: imagines verborum — image per word; the Iphigenia verse example
    # "Iam domum itionem reges Atridae parant"
    locus_1 = Background(index=1, description="forum steps")
    locus_2 = Background(index=2, description="temple portico")
    img_1 = Image(
        content="Domitius lashed by the Marcii Reges, raising hands to heaven",
        image_kind=ImageKind.WORD,
        background=locus_1,
        striking_quality="active scene; proper names sound like key Latin words",
    )
    img_2 = Image(
        content="Aesopus and Cimber dressed as Agamemnon and Menelaus from Iphigenia",
        image_kind=ImageKind.WORD,
        background=locus_2,
        striking_quality="theatrical costume makes 'Atridae' vivid and distinctive",
    )
    assert img_1.background.index < img_2.background.index   # sequence preserved


def test_example_image_memorability_rating() -> None:
    # §37: striking images adhere longest — rating the poisoning-scene image
    profile = ImageQualityProfile(
        active=True,            # defendant is holding objects, doing something
        beautiful_or_ugly=False,
        crowned_or_adorned=False,
        disfigured=False,
        comic=True,             # ram's testicles as a mnemonic is absurdly comic
    )
    score = rate_memorability(profile)
    assert score == 2   # active + comic; modest but effective


def test_example_traverse_bidirectional() -> None:
    # §§30–31: sequence must be navigable forward or backward from any point
    b1 = Background(index=1, description="entrance hall")
    b2 = Background(index=2, description="dining room")
    b3 = Background(index=3, description="garden")
    img1 = Image("cup",   ImageKind.SUBJECT_MATTER, b1)
    img2 = Image("sword", ImageKind.SUBJECT_MATTER, b2)
    img3 = Image("crown", ImageKind.SUBJECT_MATTER, b3)
    palace = MemoryPalace(backgrounds=[b1, b2, b3], images=[img1, img2, img3])
    forward  = palace.traverse(start_index=1, forward=True)
    backward = palace.traverse(start_index=3, forward=False)
    assert [im.content for im in forward]  == ["cup", "sword", "crown"]
    assert [im.content for im in backward] == ["crown", "sword", "cup"]


def test_example_argument_arrangement() -> None:
    # §18: strongest arguments bracketing the weak-but-cumulative middle
    args      = ["weakest", "strong_B", "medium", "strongest_A"]
    strengths = [1,         3,          2,         4           ]
    arranged  = arrange_arguments(args, strengths)
    # strongest_A first, strong_B last, weakest and medium in middle
    assert arranged[0] == "strongest_A"
    assert arranged[-1] == "strong_B"


def test_example_natural_vs_artificial_memory() -> None:
    # §28–29: both kinds are real; art reinforces nature and vice versa
    kinds = list(MemoryKind)
    assert MemoryKind.NATURAL    in kinds
    assert MemoryKind.ARTIFICIAL in kinds
    # The text's key claim: neither is sufficient alone
    # "Science strives by the aid of innate ability, and nature by the aid of the rules of art."


def test_example_voice_flexibility_taxonomy() -> None:
    # §§23–25: three tones subdivide into eight subtones
    conversational_subtones = list(ConversationalSubtone)   # 4
    debate_subtones         = list(DebateSubtone)           # 2
    amplification_subtones  = list(AmplificationSubtone)    # 2
    total = len(conversational_subtones) + len(debate_subtones) + len(amplification_subtones)
    assert total == 8   # "eight subdivisions" confirmed at §24


def test_example_deliberative_cause_structure() -> None:
    # §§2–9: deliberative oratory resolves tension between security and honour
    goal_security = AdvantageKind.SECURITY
    goal_honour   = AdvantageKind.HONOUR
    # §8–9: when the two conflict, each side has its own stock topics
    security_topics = ["nothing more useful than safety", "not even the gods help the reckless"]
    honour_topics   = ["virtue ought never to be renounced", "fortune favours the brave"]
    assert goal_security != goal_honour
    assert len(security_topics) > 0
    assert len(honour_topics)   > 0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Invention (inventio) — treated in Books I–II, only cross-referenced in Book III
# uncovered: Style (elocutio) / figures of speech — explicitly deferred to Book IV
# uncovered: voice stability conservation rules (§§21–22) — detailed vocal hygiene advice
#            (pause length, avoiding shrill exclamations, sustained end-of-speech flow); prose
#            description captures it better than code
# uncovered: Introduction types for epideictic (from own person, subject, hearers, subject-matter) —
#            §§11–12; taxonomic prose, no algorithmic content to model
# uncovered: Epideictic conclusion / commonplace amplification (§15) — brief note only
# uncovered: Greek memory-image catalogues (§38) — the author explicitly rejects them; only
#            the critique is modelled above, not reconstructed catalogues
