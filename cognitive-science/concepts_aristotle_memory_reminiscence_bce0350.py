"""
Aristotle (~350 BCE) — "On Memory and Reminiscence" (De Memoria et Reminiscentia)
Translated by J. I. Beare.  Source: MIT Classics (classics.mit.edu/Aristotle/memory.html)

NOTE: This file is a learning artifact, not a runnable tool.  Inline comments connect
Python identifiers to paper terminology and section references.  This departs from the
global no-comments convention because the comments are load-bearing for understanding
the text.

Two-part structure
  Part 1  — the nature and seat of memory (mneme)
  Part 2  — the mechanics of recollection (anamnesis)

Core contributions modelled here:
  1.  Memory requires lapsed time; perception and knowledge are not memory.
  2.  The seal/wax (sphragis) model: sensory stimulation imprints a phantom (phantasma).
  3.  The mnemonic image has dual aspect: absolute presentation vs. relational likeness.
  4.  Recollection is inferential search along associative movement-chains (kineseis).
  5.  Temporal indexing: successful recall requires co-activation of content + time-stamp.
  6.  The middle-point strategy and starting-point heuristic for navigating the chain.
  7.  Recollection is uniquely human; memory is shared with other animals.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Sequence

# ── Temporal domain ────────────────────────────────────────────────────────────

class TemporalDomain(Enum):
    """The three temporal horizons Aristotle distinguishes (Part 1, §§19-24)."""
    PAST    = auto()   # paper: proper object of memory (mneme)
    PRESENT = auto()   # paper: proper object of perception (aisthesis)
    FUTURE  = auto()   # paper: object of expectation / opinion (doxa)

# Memory is exclusively of the past.  Perception is only of the present; anticipation
# covers the future.  The boundary is strict: "no one would say that he remembers the
# present, when it is present" (§24-25).

# ── Impression / seal-and-wax model (Part 1, §§91-107) ────────────────────────

@dataclass
class SensoryImpression:
    """
    The mnemonic phantasma — the psychic residue left by a past perception.

    paper: 'mnemonic presentation' / 'phantasma'; also called 'affection' (pathos)
    The metaphor is a signet ring (sphragis) pressed into wax (keros): the stamp
    remains after the ring is removed (§91-93).
    """
    content:     str          # what was perceived — the 'form' retained without matter
    lapse:       float        # time elapsed since perception; must be > 0 for memory
    imprint_strength: float   # paper: depth of impression; affected by passion, age, medium

    def is_memory(self) -> bool:
        """True only when the lapse condition is met (Part 1 §37-43)."""
        return self.lapse > 0

@dataclass
class WaxMedium:
    """
    The receiving substrate — soul / sense-organ as the wax that takes the seal.

    paper: the soul is 'like wax', the percept 'like the signet ring' (§91-93).
    Optimal recall requires a medium that is neither too soft nor too hard.
    """
    texture: float  # 0.0 = too soft (quick-witted, image doesn't persist);
                    # 1.0 = too hard (slow, image not imprinted at all);
                    # ~0.5 = ideal

    def accepts_imprint(self, strength: float) -> bool:
        # Very soft or very hard media both fail (§102-107)
        too_soft = self.texture < 0.2
        too_hard = self.texture > 0.8
        if too_soft or too_hard:
            return False
        return strength > 0.0

# ── Dual-aspect of the mnemonic image (Part 1, §§119-141) ─────────────────────

class ImageMode(Enum):
    """
    A mnemonic image can be contemplated in two modes (the 'panel-painting' analogy).

    paper: 'a picture painted on a panel is at once a picture and a likeness' (§120-123)
    """
    ABSOLUTE  = auto()   # regarded in itself — a mere thought / presentation
    RELATIONAL = auto()  # regarded as a likeness of something else — a mnemonic token

@dataclass
class MnemonicImage:
    """
    The psychic object whose mode of regard determines whether recall occurs.

    Contemplated as ABSOLUTE  → bare thought, no memory triggered.
    Contemplated as RELATIONAL → functions as mnemonic token, memory occurs.
    """
    impression: SensoryImpression
    mode:       ImageMode = ImageMode.ABSOLUTE

    def triggers_memory(self) -> bool:
        """Only relational mode yields genuine remembering (Part 1 §129-142)."""
        return self.mode == ImageMode.RELATIONAL and self.impression.is_memory()

# ── Associative movement-chains — kineseis (Part 2, §§211-234) ────────────────

@dataclass
class Kinesis:
    """
    A single 'movement' in the psychic chain; the basic unit of associative recall.

    paper: kinesis (pl. kineseis); movements are ordered by nature or by custom (ethos).
    """
    label:       str           # e.g. 'milk', 'white', 'mist', 'autumn' (§273-276)
    successors:  list[str] = field(default_factory=list)  # paper: 'natural order'
    frequency:   int = 1       # paper: 'custom tends to produce the regularity of nature'
                               #        (§297-300) — high frequency → near-necessary sequence

class AssociationType(Enum):
    """
    The three starting-point relations for recollection (Part 2, §225-227).

    paper: 'from something similar, or contrary, or contiguous'
    """
    SIMILAR    = auto()   # paper: homoion
    CONTRARY   = auto()   # paper: enantion
    CONTIGUOUS = auto()   # paper: echomenon (spatially or temporally adjacent)

@dataclass
class MovementChain:
    """
    An ordered graph of kineseis encoding a past experience.

    Recollection = traversal from a chosen starting-point until the target kinesis
    is reached.  The traversal mirrors the original experiential order (pragmata).
    """
    nodes:   dict[str, Kinesis] = field(default_factory=dict)

    def add(self, k: Kinesis) -> None:
        self.nodes[k.label] = k

    def traverse(self, start: str, target: str, max_steps: int = 20) -> Optional[list[str]]:
        """
        Greedy BFS along successor links.

        paper: 'we hunt up the series (of kineseis) ... until finally we experience
                the one after which customarily comes that which we seek' (§223-225)
        Returns the path if target is reachable, None otherwise.
        """
        if start not in self.nodes:
            return None
        visited: set[str] = set()
        queue:   list[list[str]] = [[start]]
        steps = 0
        while queue and steps < max_steps:
            path = queue.pop(0)
            current = path[-1]
            if current == target:
                return path
            if current in visited:
                continue
            visited.add(current)
            node = self.nodes.get(current)
            if node is None:
                continue
            # Sort successors by frequency descending — custom overrides bare nature
            successors = sorted(
                node.successors,
                key=lambda s: self.nodes[s].frequency if s in self.nodes else 0,
                reverse=True,
            )
            for s in successors:
                if s not in visited:
                    queue.append(path + [s])
            steps += 1
        return None  # paper: recollection fails; 'he no longer remembers' (§258-261)

# ── Middle-point strategy (Part 2, §§277-295) ─────────────────────────────────

def middle_point(sequence: Sequence[str]) -> Optional[str]:
    """
    Return the median node of an ordered sequence.

    paper: 'the middle point among all things is a good mnemonic starting-point
            from which to reach any of them' (§277-279).
    The integer series A,B,G,D,E,Z,I,H,O (§281) illustrates bidirectional reach
    from a central node.
    """
    if not sequence:
        return None
    return sequence[len(sequence) // 2]

# ── Temporal indexing (Part 2, §§312-357) ─────────────────────────────────────

@dataclass
class RecallAttempt:
    """
    A full recall event requires the simultaneous activation of two movements.

    paper: 'when the movement corresponding to the object and that corresponding
            to its time concur, then one actually remembers' (§337-339)
    """
    content_movement:  Optional[str]   # kinesis for the factual content
    time_movement:     Optional[float] # proportional representation of elapsed time
                                       # paper: 'something proportional to their distances'
                                       #        (§325-328) — spatial-ratio analogy

    def succeeds(self) -> bool:
        """Both movements must be present and concurrent (§337-341)."""
        return (
            self.content_movement is not None
            and self.time_movement is not None
            and self.time_movement >= 0.0
        )

    def is_determinate(self) -> bool:
        """
        True when the temporal notion is precise ('he did this the day before yesterday').
        Indeterminate time still permits genuine memory (§349-357).
        """
        return self.time_movement is not None and self.time_movement > 0.0

# ── Memory vs. Recollection — faculty distinction (Parts 1-2) ─────────────────

class Faculty(Enum):
    """
    The seat of each capacity (Part 1 §80-85; Part 2 §362-370).
    """
    SENSE_PERCEPTION = auto()  # paper: aisthesis / sensus communis — seat of memory
    INTELLECT        = auto()  # paper: nous — seat of scientific knowledge; memory only
                               #        incidentally involves intellect

@dataclass
class MemoryFaculty:
    """
    Mneme (memory proper): passive retention; shared with animals that perceive time.

    paper: 'only those animals which perceive time remember' (§41-42)
    """
    faculty:  Faculty = Faculty.SENSE_PERCEPTION
    temporal: bool    = True   # must perceive/represent time to have memory at all

@dataclass
class RecollectionFaculty:
    """
    Anamnesis (recollection): active inferential search; uniquely human.

    paper: 'recollection is, as it were, a mode of inference' (§363-365);
           only beings capable of deliberation (bouleusis) can recollect (§367-370).
    Crucially: recollecting always implies remembering, but memory does not imply
    recollection (Part 2 §199-202).
    """
    faculty:     Faculty = Faculty.SENSE_PERCEPTION  # corporeal seat (§371)
    inferential: bool    = True    # distinguishes anamnesis from mneme
    deliberate:  bool    = True    # requires bouleusis; not found in non-human animals

# ── Memory pathology — failed imprinting and failed recall (Part 1 §94-107) ───

@dataclass
class ImprintFailure:
    """
    Cases where no mnemonic impression forms despite a sensory event.

    paper: 'as no impression would be formed if the movement of the seal were to
            impinge on running water' (§94-97)
    """
    cause: str   # e.g. 'strong passion', 'extreme youth', 'extreme old age',
                 #       'too-soft medium', 'too-hard medium'

@dataclass
class RecollectionDiscomfort:
    """
    Somatic distress when recollection fails and the search-movement persists.

    paper: 'it excites a feeling of discomfort which ... persists in them' (§373-376);
           especially marked in melancholic temperament because moisture around the
           sensus communis is set in motion and not easily stilled (§381-390).
    """
    persists_after_abandon: bool = True    # the search-motion carries on involuntarily
    temperament:            str  = "melancholic"  # paper: most powerfully moved by phantasms

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_seal_wax_impression() -> None:
    """Illustrate imprint formation on a well-tempered medium (Part 1 §91-107)."""
    medium = WaxMedium(texture=0.5)           # ideal — neither too soft nor too hard
    impression = SensoryImpression(
        content="the colour white",
        lapse=0.0,                            # at the moment of perception: NOT memory yet
        imprint_strength=0.8,
    )
    assert not impression.is_memory()         # lapse == 0 → perception, not memory
    assert medium.accepts_imprint(impression.imprint_strength)

    impression.lapse = 3600.0                 # one hour later
    assert impression.is_memory()

def test_example_dual_aspect_image() -> None:
    """
    The panel-painting analogy: same image, two modes of contemplation (Part 1 §120-141).
    """
    imp = SensoryImpression(content="Koriskos", lapse=86400.0, imprint_strength=0.6)
    img = MnemonicImage(impression=imp, mode=ImageMode.ABSOLUTE)
    assert not img.triggers_memory()          # regarded as bare thought: no recall

    img.mode = ImageMode.RELATIONAL
    assert img.triggers_memory()              # regarded as likeness of Koriskos: memory!

def test_example_associative_chain_traversal() -> None:
    """
    Recollection as BFS over movement-chain (Part 2 §211-277).
    Aristotle's own example: milk → white → mist → autumn (§273-276).
    """
    chain = MovementChain()
    for node, succs, freq in [
        ("milk",   ["white"],  1),
        ("white",  ["mist"],   2),
        ("mist",   ["moist"],  1),
        ("moist",  ["autumn"], 3),
        ("autumn", [],         1),
    ]:
        chain.add(Kinesis(label=node, successors=succs, frequency=freq))

    path = chain.traverse(start="milk", target="autumn")
    assert path == ["milk", "white", "mist", "moist", "autumn"]

def test_example_middle_point_strategy() -> None:
    """
    The α,β,γ,δ,ε,ζ,η,θ,ι series: starting from the middle reaches either end
    (Part 2 §278-295).
    """
    series = list("ΑΒΓΔΕΖΗΘΙ")              # Aristotle's nine-term Greek sequence
    mid = middle_point(series)
    assert mid == "Ε"                        # index 4 of a 9-element sequence

def test_example_recall_requires_temporal_concurrence() -> None:
    """
    Content-movement alone or time-movement alone is insufficient (Part 2 §337-348).
    """
    # Content present, no time-stamp → not genuine memory
    attempt_a = RecallAttempt(content_movement="autumn", time_movement=None)
    assert not attempt_a.succeeds()

    # Both present → memory succeeds
    attempt_b = RecallAttempt(content_movement="autumn", time_movement=365.0)
    assert attempt_b.succeeds()

def test_example_faculty_distinction() -> None:
    """
    Memory is shared; recollection is uniquely human and inferential (Parts 1-2).
    """
    mneme     = MemoryFaculty(faculty=Faculty.SENSE_PERCEPTION, temporal=True)
    anamnesis = RecollectionFaculty(inferential=True, deliberate=True)

    # An animal with time-perception can have mneme but not anamnesis
    assert mneme.temporal
    assert anamnesis.inferential and anamnesis.deliberate

def test_example_imprint_failure_pathologies() -> None:
    """
    Edge cases where the seal fails to take (Part 1 §94-107).
    """
    soft_medium  = WaxMedium(texture=0.1)   # too soft — e.g. quick-witted children
    hard_medium  = WaxMedium(texture=0.9)   # too hard — e.g. very old persons
    good_medium  = WaxMedium(texture=0.5)

    strength = 0.7
    assert not soft_medium.accepts_imprint(strength)
    assert not hard_medium.accepts_imprint(strength)
    assert good_medium.accepts_imprint(strength)

def test_example_recollection_discomfort() -> None:
    """
    Somatic persistence of a failed search-movement (Part 2 §371-390).
    Melancholic persons suffer most because moisture around the sensus communis
    is set in motion and does not easily come to rest.
    """
    discomfort = RecollectionDiscomfort(
        persists_after_abandon=True,
        temperament="melancholic",
    )
    # Comfort restored only when target movement finally presents itself
    assert discomfort.persists_after_abandon

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: sensus communis as unified time-perceiving faculty — Aristotle's
#            broader theory (from De Anima) is assumed; modelling it here would
#            require the full faculty psychology, which is beyond this text.
# uncovered: proportional representation of temporal distance (ratio analogy,
#            §321-337) — the geometric diagram is partially corrupt in the
#            manuscript; a correct code model cannot be constructed from the text alone.
# uncovered: the 'science of expectation' / divination remark (§19-21) —
#            a passing aside, not a developed contribution.
# uncovered: non-human animal memory distribution (§69-79) — empirical natural-
#            history content; not a formal mechanism that maps to code.
# uncovered: dwarfism / bodily proportion affecting memory (§393-399) —
#            speculative physiology; no formal model is possible from the text.
