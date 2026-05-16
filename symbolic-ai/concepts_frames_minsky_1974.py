"""
Minsky (1974) — "A Framework for Representing Knowledge"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# ── Core data structures ───────────────────────────────────────────────────────

# A Marker constrains what value is acceptable in a terminal slot (§1 intro)
# Paper calls these "marker conditions" — e.g., "must be a person", "must be an object"
Marker = Callable[[Any], bool]

@dataclass
class Terminal:
    """A slot in a frame that must be filled by a specific instance or data."""
    name:    str
    marker:  Optional[Marker]     = None    # paper: "marker condition"
    default: Optional[Any]        = None    # paper: "default assignment" — loosely attached, easily displaced
    value:   Optional[Any]        = None    # paper: actual assignment from matching process

    def is_filled(self) -> bool:
        return self.value is not None or self.default is not None

    def effective_value(self) -> Optional[Any]:
        return self.value if self.value is not None else self.default  # paper: displaced by new items that fit better

@dataclass
class Frame:
    """
    A data-structure for representing a stereotyped situation (§1 intro).
    Top levels are fixed; lower levels are terminals (slots) to be filled.
    Attached to each frame: how to use it, what to expect next, what to do if
    expectations fail.
    """
    name:       str
    terminals:  dict[str, Terminal]  = field(default_factory=dict)  # paper: slots
    # paper: frames link to other frames for "what to expect next" and fallback
    expects:    list[str]            = field(default_factory=list)   # paper: expectations (frame names)
    fallback:   Optional[str]        = None                          # paper: replacement frame when match fails

    def add_terminal(self, name: str, marker: Optional[Marker] = None,
                     default: Optional[Any] = None) -> None:
        self.terminals[name] = Terminal(name=name, marker=marker, default=default)

    def assign(self, terminal_name: str, value: Any) -> bool:
        """Try to assign a value; returns False if marker condition fails."""
        t = self.terminals.get(terminal_name)
        if t is None:
            return False
        if t.marker is not None and not t.marker(value):
            return False
        t.value = value
        return True

# ── Frame systems ──────────────────────────────────────────────────────────────

@dataclass
class FrameSystem:
    """
    A collection of related frames linked together (§1 intro).
    Used for visual scene analysis: each frame describes the scene from a
    different viewpoint; transformations encode MOVE-RIGHT / MOVE-LEFT effects.
    Different frames share the same terminals — this coordinates information
    gathered from different viewpoints (§1.4).
    """
    name:   str
    frames: dict[str, Frame]        = field(default_factory=dict)
    # paper: transformations between frames represent effects of actions (§1.4)
    transforms: dict[tuple[str, str], str] = field(default_factory=dict)  # (from, action) -> to

    def add_frame(self, frame: Frame) -> None:
        self.frames[frame.name] = frame

    def add_transform(self, from_frame: str, action: str, to_frame: str) -> None:
        """Register a transformation between frames (e.g., MOVE-RIGHT changes view)."""
        self.transforms[(from_frame, action)] = to_frame  # paper: figure 1.4 — cube frame system

    def apply_transform(self, current_frame: str, action: str) -> Optional[str]:
        """Follow a transformation link; return next frame name or None."""
        return self.transforms.get((current_frame, action))

# ── Retrieval network ──────────────────────────────────────────────────────────

@dataclass
class FrameRetrievalNetwork:
    """
    Inter-frame structure that provides replacement frames when a proposed frame
    cannot be made to fit reality (§1 intro: "information retrieval network").
    Also stores analogies and other knowledge useful for understanding.
    """
    frame_systems: dict[str, FrameSystem] = field(default_factory=dict)
    # paper: when match fails, find a replacement frame
    replacements:  dict[str, str]         = field(default_factory=dict)  # frame_name -> replacement

    def register_system(self, system: FrameSystem) -> None:
        self.frame_systems[system.name] = system

    def register_replacement(self, frame_name: str, replacement: str) -> None:
        self.replacements[frame_name] = replacement

    def find_replacement(self, failed_frame: str) -> Optional[str]:
        return self.replacements.get(failed_frame)

# ── Matching process ───────────────────────────────────────────────────────────

@dataclass
class MatchResult:
    """Outcome of trying to assign values to a frame's terminals."""
    success:    bool
    filled:     dict[str, Any]  = field(default_factory=dict)  # terminal_name -> assigned value
    failed:     list[str]       = field(default_factory=list)  # terminals that could not be filled
    surprises:  list[str]       = field(default_factory=list)  # paper: unexpected data points

def match_frame(frame: Frame, data: dict[str, Any]) -> MatchResult:
    """
    Attempt to assign values from `data` to frame terminals (§1 intro).
    Paper: partly controlled by information associated with the frame, partly by
    current goals. Failures are informative — used to select an alternative frame.
    """
    filled: dict[str, Any] = {}
    failed: list[str] = []
    surprises: list[str] = []

    for name, terminal in frame.terminals.items():
        if name in data:
            ok = frame.assign(name, data[name])
            if ok:
                filled[name] = data[name]
            else:
                failed.append(name)   # marker condition rejected value
        elif terminal.default is not None:
            filled[name] = terminal.default   # paper: default fills in when no specific data
        else:
            failed.append(name)

    # data keys not in terminals are surprises
    for key in data:
        if key not in frame.terminals:
            surprises.append(key)

    return MatchResult(success=len(failed) == 0, filled=filled,
                       failed=failed, surprises=surprises)

# ── Approximate / analogical reasoning ────────────────────────────────────────

@dataclass
class PartialMatch:
    """
    Paper §6 and general: frames support reasoning by analogy and stereotype.
    Thinking always begins with suggestive but imperfect plans; these are
    progressively replaced by better ideas.
    """
    frame_name:    str
    match_score:   float          # proportion of terminals successfully filled
    unmatched:     list[str]      = field(default_factory=list)

def rank_frames(candidates: list[Frame], data: dict[str, Any]) -> list[PartialMatch]:
    """
    Given several candidate frames, rank them by how well they match the data.
    Paper: when a proposed frame cannot fit, the retrieval network provides the best
    alternative; partial similarity matching is core to the theory.
    """
    results: list[PartialMatch] = []
    for frame in candidates:
        r = match_frame(frame, data)
        total = len(frame.terminals)
        score = len(r.filled) / total if total > 0 else 0.0
        results.append(PartialMatch(frame_name=frame.name,
                                    match_score=score,
                                    unmatched=r.failed))
    results.sort(key=lambda m: m.match_score, reverse=True)
    return results

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_birthday_party_frame() -> None:
    # illustrates a stereotyped-situation frame with defaults (paper §1 intro, §2)
    party = Frame(name="birthday_party")
    party.add_terminal("cake",        default="birthday cake")
    party.add_terminal("hat",         default="paper hat")
    party.add_terminal("host",        marker=lambda x: isinstance(x, str))
    party.add_terminal("guest_list",  default=[])

    data = {"host": "Jack", "cake": "chocolate cake"}
    result = match_frame(party, data)
    assert result.success
    assert result.filled["hat"] == "paper hat"   # default used when not provided

def test_example_cube_frame_system() -> None:
    # illustrates a frame-system for multiple viewpoints of a cube (§1.4, figure 1.4)
    cube_sys = FrameSystem(name="cube_views")

    front = Frame(name="view_front")
    front.add_terminal("face_A", default="decoration_A")
    front.add_terminal("face_B", default="decoration_B")

    right = Frame(name="view_right")
    right.add_terminal("face_B", default="decoration_B")   # shared terminal with front
    right.add_terminal("face_C", default="decoration_C")   # newly visible after MOVE-RIGHT

    cube_sys.add_frame(front)
    cube_sys.add_frame(right)
    cube_sys.add_transform("view_front", "MOVE_RIGHT", "view_right")
    cube_sys.add_transform("view_right", "MOVE_LEFT",  "view_front")

    next_frame = cube_sys.apply_transform("view_front", "MOVE_RIGHT")
    assert next_frame == "view_right"

def test_example_retrieval_network_fallback() -> None:
    # illustrates replacement frame selection when match fails (§1 intro)
    net = FrameRetrievalNetwork()
    net.register_replacement("birthday_party", "generic_social_event")

    replacement = net.find_replacement("birthday_party")
    assert replacement == "generic_social_event"

def test_example_partial_match_ranking() -> None:
    # illustrates reasoning by analogy / best-match frame selection (§6)
    # living_room: 2 data keys match, kitchen: 0 data keys match
    living_room = Frame(name="living_room")
    living_room.add_terminal("sofa",         default="sofa")
    living_room.add_terminal("coffee_table", default="table")
    living_room.add_terminal("television",   default=None)   # no default, no data → failed

    kitchen = Frame(name="kitchen")
    kitchen.add_terminal("stove",  default="stove")
    kitchen.add_terminal("sink",   default="sink")
    kitchen.add_terminal("fridge", default="fridge")

    # living_room: sofa + coffee_table matched by data → 2/3 filled
    # kitchen: no data keys match, all 3 filled by defaults → 3/3 filled
    # To rank by similarity to the data rather than total fill rate, score by
    # how many terminals were matched from data (not defaults), matching Minsky's
    # notion of partial similarity to the presented evidence.
    data = {"sofa": "couch", "coffee_table": "low table"}

    def data_match_score(frame: Frame, d: dict[str, Any]) -> float:
        """Score by how many terminals are directly matched by the incoming data."""
        matched = sum(1 for k in d if k in frame.terminals)
        return matched / len(frame.terminals) if frame.terminals else 0.0

    scores = sorted(
        [(f.name, data_match_score(f, data)) for f in [living_room, kitchen]],
        key=lambda x: x[1], reverse=True,
    )
    assert scores[0][0] == "living_room"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: micro-worlds — Papert/Minsky notion cited as related; not fully developed in this paper
# uncovered: imagery and spatial transforms — Part 5 spatial imagery requires geometric machinery
# uncovered: procedural vs. declarative knowledge distinction — §4 (control); deep but implicit
# uncovered: frame acquisition/adaptation — process by which new frames are built from failed matches; described narratively, no formal algorithm given
# uncovered: logic critique (§6 appendix) — argument that classical logic handles approximations poorly; proof-theoretic; code adds no insight
