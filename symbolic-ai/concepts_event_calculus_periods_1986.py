"""
Kowalski & Sergot (1986) — "A Logic-based Calculus of Events"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Core Distinction: Events vs States ────────────────────────────────────────
# Situation calculus: global states.
# Event calculus: local *events* and the *time periods* they start or end.  (§1)
# Key: events are the primary objects; periods are derived from events.

# ── Time Periods ───────────────────────────────────────────────────────────────
# A period has a start event and possibly an end event.              (§2)
# paper: "after(e)" names the period that starts at event e.
# paper: "before(e)" names the period that ends at event e.

@dataclass
class Event:
    name: str             # paper: E1, E2, E3, E4 in the narrative example
    time: Optional[int]   # paper: Time(e, t) — optional explicit timestamp

@dataclass
class Period:
    """A time interval, bounded by start/end events."""
    start_event: Event              # paper: after(e) starts at e
    end_event: Optional[Event]      # paper: initially undefined; set by later events

    def contains_time(self, t: int) -> bool:
        # paper: "t in p" — used to determine a property's value at instant t  (§2)
        if self.start_event.time is None:
            return False
        start = self.start_event.time
        end   = self.end_event.time if (self.end_event and self.end_event.time is not None) else None
        if end is None:
            return t >= start
        return start <= t < end

# ── Holds-for Relation ────────────────────────────────────────────────────────
# paper: "x has rank y for period p"                                 (§2)
# Horn clause: x_has_rank_y_for_period_after_e if e is an event of hiring x as y.

@dataclass
class HoldsFor:
    """Records that individual `entity` has property `value` during `period`."""
    entity: str        # paper: x — individual whose rank is tracked
    property_name: str # paper: "rank" or another fluent (paper: "rank")
    value: str         # paper: y — the property value (e.g. "lecturer")
    period: Period     # paper: p — the period for which x has rank y

    def holds_at(self, t: int) -> bool:
        # paper: "x has rank y at time t if x has rank y for period p and t in p"
        return self.period.contains_time(t)

# ── Event Descriptions ────────────────────────────────────────────────────────
# Each event has a type (hire, leave, promote) and arguments.        (§2)
# An event of hiring x as y: starts period after(e) with x having rank y.
# An event of x leaving as y: ends a period with x having rank y.
# An event of promoting x from y to z: ends rank-y period, starts rank-z period.

@dataclass
class HireEvent(Event):
    person: str   # paper: Mary
    rank: str     # paper: lecturer

@dataclass
class LeaveEvent(Event):
    person: str
    rank: str

@dataclass
class PromoteEvent(Event):
    person: str
    old_rank: str
    new_rank: str

# ── Knowledge Base: Additive Updates ─────────────────────────────────────────
# Updates are additive: new knowledge is added, not deleted.         (§2, property 1)
# "That a relationship no longer holds is represented by adding information
#  which implies the end of the time period."

@dataclass
class EventKnowledgeBase:
    events:    list[Event]      = field(default_factory=list)
    holds_for: list[HoldsFor]   = field(default_factory=list)

    def add_event(self, e: Event) -> None:
        # paper: update = addition of new knowledge; no deletion
        self.events.append(e)

    def query_rank_at(self, entity: str, t: int) -> Optional[str]:
        # paper: "x has rank y at time t if x has rank y for period p and t in p"
        for hf in self.holds_for:
            if hf.entity == entity and hf.holds_at(t):
                return hf.value
        return None

# ── Period Merging via Negation as Failure ───────────────────────────────────
# Two periods are identical if:
#   (1) same individual and same rank,
#   (2) one starts before the other ends, and
#   (3) *no event* affecting that individual's rank occurred in between.
# The "no event" condition is formalized via *negation as failure*.  (§2)
# This is the non-monotonic part: conclusions are withdrawn if a contradicting
# event is later discovered.

def periods_are_connected(
    p1: Period,
    p2: Period,
    intervening_events: list[Event],
) -> bool:
    # paper: "cannot be shown that an event has occurred which affects the
    #         individual's rank, after the start of the first period and before
    #         the end of the second"
    if p1.start_event.time is None or p2.end_event is None or p2.end_event.time is None:
        return False
    start = p1.start_event.time
    end   = p2.end_event.time
    for e in intervening_events:
        if e.time is not None and start < e.time < end:
            return False   # intervening event found → periods are not the same
    return True            # negation as failure: assume connected unless disproven

# ── Ordering Relation on Events ───────────────────────────────────────────────
# e < e' if Time(e, t) and Time(e', t') and t is earlier than t'.  (§2)
# Alternatively, ordering can be defined explicitly without timestamps.

def event_before(e1: Event, e2: Event) -> bool:
    # paper: "e < e′ if Time(e, t) and Time(e′, t′) and t is chronologically earlier than t′"
    if e1.time is None or e2.time is None:
        return False
    return e1.time < e2.time

# ── Symmetric Past/Future Treatment ──────────────────────────────────────────
# Events can be assimilated in any order, independent of when they occurred.  (§2, property 3)
# Example: John's departure (E2) is recorded before his hiring — still consistent.

def illustrate_order_independence() -> tuple[HireEvent, LeaveEvent]:
    # paper: "updates can be assimilated in any order… independently of the order
    #         in which events actually took place"
    leave = LeaveEvent(name="E2", time=197506, person="John", rank="lecturer")
    hire  = HireEvent(name="E1",  time=197005, person="Mary", rank="lecturer")
    # Note: leave was recorded as update (2) before hire's effects; still coherent.
    return hire, leave

# ── Concurrent Events ─────────────────────────────────────────────────────────
# Two distinct events can share the same timestamp.                  (§2, property 5)
# E2 (John leaves as lecturer) and E4 (Mary promoted) both occur 1 June 1975.

def are_concurrent(e1: Event, e2: Event) -> bool:
    # paper: "two events E2 and E4 are distinct even though they take place simultaneously"
    return e1.time == e2.time and e1.name != e2.name

# ── Horn Clause Representation ────────────────────────────────────────────────
# The event calculus is expressed entirely in Horn clauses + negation as failure,
# making it directly executable as a Prolog logic program.           (§1)
# Example Horn clause (paper notation, not Python):
#   x has_rank y for period after(e)
#   if e is_event_of hiring x as y.

# ── Database Semantics ────────────────────────────────────────────────────────
# Conventional DB: arbitrary add/delete of facts.
# Event calculus: only additions; deletions are implied by end-of-period events.  (§2, property 2)
# This imposes extra semantic structure (events cause changes, not arbitrary writes).

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_narrative_updates() -> None:
    # Illustrates §2: four narrative updates produce overlapping time periods.
    e1 = HireEvent(name="E1",   time=19700510, person="Mary", rank="lecturer")
    e2 = LeaveEvent(name="E2",  time=19750601, person="John", rank="lecturer")
    e3 = LeaveEvent(name="E3",  time=19801001, person="Mary", rank="professor")
    e4 = PromoteEvent(name="E4", time=19750601, person="Mary", old_rank="lecturer", new_rank="professor")

    p_mary_lecturer = Period(start_event=e1, end_event=e4)
    p_mary_professor = Period(start_event=e4, end_event=e3)

    # Mary is lecturer before promotion, professor after.
    assert p_mary_lecturer.contains_time(19700511)     # 11 May 1970
    assert not p_mary_lecturer.contains_time(19750701) # after promotion
    assert p_mary_professor.contains_time(19780216)    # 16 Feb 1978

def test_example_rank_query() -> None:
    # Illustrates "x has rank y at time t if x has rank y for period p and t in p"
    e1 = HireEvent(name="E1", time=1970, person="Mary", rank="lecturer")
    e4 = PromoteEvent(name="E4", time=1975, person="Mary", old_rank="lecturer", new_rank="professor")
    period = Period(start_event=e1, end_event=e4)
    hf = HoldsFor(entity="Mary", property_name="rank", value="lecturer", period=period)
    assert hf.holds_at(1971)
    assert not hf.holds_at(1976)

def test_example_periods_connected_via_negation_as_failure() -> None:
    # Illustrates the default reasoning for period merging.
    e1 = Event(name="E1", time=1970)
    e4 = Event(name="E4", time=1975)
    p1 = Period(start_event=e1, end_event=None)
    p2 = Period(start_event=e4, end_event=Event(name="E3", time=1980))
    # No intervening event → periods are connected (by negation as failure).
    assert periods_are_connected(p1, p2, intervening_events=[])
    # Intervening event in 1978 → not connected.
    mid_event = Event(name="Ex", time=1978)
    assert not periods_are_connected(p1, p2, intervening_events=[mid_event])

def test_example_concurrent_events() -> None:
    # Illustrates §2 property 5: E2 and E4 are distinct but simultaneous.
    e2 = LeaveEvent(name="E2",  time=19750601, person="John", rank="lecturer")
    e4 = PromoteEvent(name="E4", time=19750601, person="Mary", old_rank="lecturer", new_rank="professor")
    assert are_concurrent(e2, e4)

def test_example_event_ordering() -> None:
    # Illustrates the ordering relation e < e'.
    e1 = Event(name="E1", time=1970)
    e2 = Event(name="E2", time=1975)
    assert event_before(e1, e2)
    assert not event_before(e2, e1)

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full Prolog/Horn-clause encoding — executable logic program; better represented in Prolog than Python
# uncovered: unification-based period equality proof — requires unification engine; beyond stub scope
# uncovered: integrity constraints and preconditions of events — paper explicitly sets aside (§2)
# uncovered: narrative understanding application (beyond database) — application domain; no new data structures
# uncovered: formal negation-as-failure semantics — requires full SLDNF resolution; not modelled here
