"""
List, Hill, Forkel, Blum (2023) — "Representing and Computing Uncertainty in Phonological Reconstruction"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import NamedTuple

# ── Core data model ───────────────────────────────────────────────────────────

# paper: "phone" — a segment in a phonetic word form (IPA symbol or gap marker)
Phone = str

# paper: "proto-sound" or "proto-segment" — a reconstructed phone at one alignment column
ProtoSound = str

# paper: "gap" — the gap symbol used in phonetic alignments (§ Frequently Confused Sounds)
GAP: Phone = "-"

# paper: "sound" | delimiter notation (§ Representing Fuzzy Reconstructions)
# e.g. "a|i" means either /a/ or /i/ is possible at this position
UNCERTAINTY_SEP = "|"


@dataclass
class CognateSet:
    """paper: "cognate set" — a set of word forms across related languages that
    descend from a common ancestor form (§ Materials)."""
    set_id: int
    concept: str                              # e.g. "belly", "granddaughter"
    reflexes: dict[str, list[Phone]]          # language -> tokenized word form
    expert_protoform: list[Phone] | None      # paper: "gold standard" reconstruction


@dataclass
class AlignedCognateSet:
    """paper: "phonetic alignment" — reflexes and proto-form arranged in columns
    so corresponding sounds occupy the same column (§ Methods, Fig. 1a)."""
    cognate_set: CognateSet
    alignment: list[dict[str, Phone]]         # list of columns; each col maps lang -> phone
    alignment_size: int                       # paper: "alignment size" = number of columns


# ── Fuzzy proto-form representation ──────────────────────────────────────────

@dataclass
class FuzzyProtoForm:
    """paper: "fuzzy proto-form" — a proto-form where one or more positions hold
    multiple alternative sounds separated by '|' (§ Representing Fuzzy Reconstructions).

    A form like [p, "a|i", t] is read as a regex matching both [p,a,t] and [p,i,t].
    The Cartesian-product semantics mean two uncertain positions produce 2×2=4 candidates."""
    segments: list[str]                       # each entry is a Phone or "A|B|C"

    def is_certain(self) -> bool:
        """paper: "certain" — all ten predictors agreed on every segment (§ Evaluation)."""
        return all(UNCERTAINTY_SEP not in seg for seg in self.segments)

    def candidates(self) -> list[list[Phone]]:
        """paper: Cartesian-product expansion of a fuzzy form (§ Representing Fuzzy…).
        WARNING: size explodes; for illustration only."""
        import itertools
        options = [seg.split(UNCERTAINTY_SEP) for seg in self.segments]
        return [list(combo) for combo in itertools.product(*options)]


# ── Frequency-based aggregation ───────────────────────────────────────────────

@dataclass
class SoundFrequency:
    """Frequency count of a proto-sound at one alignment column across N trials."""
    sound: ProtoSound
    freq: int                                 # how many of N predictors proposed this sound


def aggregate_predictions(
    per_predictor_forms: list[list[Phone]],   # paper: "10 proto-form predictors"
) -> list[list[SoundFrequency]]:
    """paper: "count for each position in the original alignment how often which
    proto-sound occurs" (§ Computing Fuzzy Reconstructions).

    Returns per-column frequency tables; the caller converts to FuzzyProtoForm."""
    from collections import Counter
    if not per_predictor_forms:
        return []
    n_cols = max(len(f) for f in per_predictor_forms)
    result: list[list[SoundFrequency]] = []
    for col in range(n_cols):
        counts: Counter[str] = Counter()
        for form in per_predictor_forms:
            sound = form[col] if col < len(form) else GAP
            counts[sound] += 1
        result.append([SoundFrequency(s, c) for s, c in counts.most_common()])
    return result


def frequencies_to_fuzzy(
    col_freqs: list[list[SoundFrequency]],
) -> FuzzyProtoForm:
    """Convert per-column frequency tables to the pipe-separated fuzzy notation."""
    segments: list[str] = []
    for col in col_freqs:
        sounds = [sf.sound for sf in col]
        segments.append(UNCERTAINTY_SEP.join(sounds) if len(sounds) > 1 else sounds[0])
    return FuzzyProtoForm(segments=segments)


# ── Subsampling workflow ───────────────────────────────────────────────────────

@dataclass
class SubsamplingConfig:
    """paper: "default settings" for the fuzzy reconstruction workflow (§ Computing…).

    n_predictors=10 and drop_fraction=0.1 means 10 independent predictors, each
    trained after discarding 10% of reflexes at random."""
    n_predictors: int   = 10                  # paper: "10 proto-form predictors"
    drop_fraction: float = 0.1               # paper: "remove 10% of the word forms"


def build_predictor_sample(
    aligned: AlignedCognateSet,
    drop_fraction: float,
    rng_seed: int,
) -> AlignedCognateSet:
    """paper: "draw several samples … drop a certain number of words" (§ Computing…).
    Returns a copy of the aligned cognate set with ~drop_fraction reflexes removed."""
    # stub: actual implementation uses LingRex (§ Implementation)
    return aligned


# ── Quintile visualization ────────────────────────────────────────────────────

QUINTILE_ROWS = 5  # paper: "table with five rows" converted from 10 → 5 (§ Visualizing…)

@dataclass
class QuintileColumn:
    """paper: "quintile representation" — a column in the EDICTOR visualization
    that compresses 10-predictor frequency data into 5 rows (Fig. 1b)."""
    rows: list[ProtoSound | None]             # QUINTILE_ROWS entries; None = empty cell

    @classmethod
    def from_frequencies(cls, freqs: list[SoundFrequency], n_predictors: int = 10) -> QuintileColumn:
        """Map N-trial counts to QUINTILE_ROWS cells by binning frequency ranges."""
        rows: list[ProtoSound | None] = [None] * QUINTILE_ROWS
        bucket = n_predictors // QUINTILE_ROWS  # paper: each row represents 2 trials
        for i, sf in enumerate(freqs[:QUINTILE_ROWS]):
            bin_idx = min(sf.freq // bucket, QUINTILE_ROWS - 1)
            rows[bin_idx] = sf.sound
        return cls(rows=rows)


# ── Evaluation categories ──────────────────────────────────────────────────────

@dataclass
class ReconstructionResult:
    """paper: Table 3 categories used to evaluate the method (§ Proportion of Fuzzy…)."""
    cognate_set_id: int
    fuzzy_form: FuzzyProtoForm
    expert_form: list[Phone] | None

    def is_correct(self) -> bool:
        """paper: "correct" — certain AND matches expert reconstruction."""
        if not self.is_certain():
            return False
        return self.fuzzy_form.segments == self.expert_form

    def is_certain(self) -> bool:
        return self.fuzzy_form.is_certain()


@dataclass
class DatasetSummary:
    """paper: Table 3 — per-dataset aggregate scores (§ Proportion of Fuzzy…)."""
    dataset_name: str                         # "Burmish", "Karen", or "Panoan"
    total_cognate_sets: int
    correct: int                              # certain AND matches expert
    false_count: int                          # uncertain OR does not match
    certain: int                              # all 10 trials agree
    uncertain: int                            # at least one trial disagrees
    avg_alignment_size_correct: float
    avg_alignment_size_false: float


# ── Confused-sound pairs ───────────────────────────────────────────────────────

class ConfusedPair(NamedTuple):
    """paper: "frequently confused sounds" — Table 4 (§ Frequently Confused Sounds).
    Frequency = number of cognate sets in which alternatives were proposed."""
    sound_a: ProtoSound
    sound_b: ProtoSound
    frequency: int


def top_confused_pairs(
    results: list[ReconstructionResult],
    n: int = 10,
) -> list[ConfusedPair]:
    """Count how often each unordered sound pair co-appears as alternatives in a
    fuzzy position; return the top-n most frequent (§ Frequently Confused Sounds)."""
    from collections import Counter
    pair_counts: Counter[tuple[str, str]] = Counter()
    for res in results:
        for seg in res.fuzzy_form.segments:
            sounds = seg.split(UNCERTAINTY_SEP)
            if len(sounds) >= 2:
                # canonical order: alphabetically smaller first
                s0, s1 = sorted(sounds[:2])
                pair_counts[(s0, s1)] += 1
    return [
        ConfusedPair(a, b, cnt)
        for (a, b), cnt in pair_counts.most_common(n)
    ]


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_fuzzy_representation() -> None:
    # pipe notation: [p, a|i, t] matches [p,a,t] and [p,i,t] via Cartesian product
    form = FuzzyProtoForm(segments=["p", "a|i", "t"])
    assert not form.is_certain()
    candidates = form.candidates()
    assert ["p", "a", "t"] in candidates
    assert ["p", "i", "t"] in candidates
    assert len(candidates) == 2


def test_example_certain_form() -> None:
    # a form with no alternatives is "certain" (§ Evaluation, Table 3)
    form = FuzzyProtoForm(segments=["p", "a", "t"])
    assert form.is_certain()
    assert form.candidates() == [["p", "a", "t"]]


def test_example_aggregate_predictions() -> None:
    # ten predictors; column 0 is always "p"; column 1 has 7×"a" and 3×"i"
    preds: list[list[Phone]] = [["p", "a"], ["p", "a"], ["p", "i"],
                                 ["p", "a"], ["p", "a"], ["p", "i"],
                                 ["p", "a"], ["p", "a"], ["p", "a"],
                                 ["p", "i"]]
    col_freqs = aggregate_predictions(preds)
    assert len(col_freqs) == 2
    # column 0: only "p"
    assert col_freqs[0][0].sound == "p" and col_freqs[0][0].freq == 10
    # column 1: "a" (7) then "i" (3)
    assert col_freqs[1][0].sound == "a" and col_freqs[1][0].freq == 7


def test_example_quintile_column() -> None:
    # 10 predictors → 5 rows; a sound seen 10× occupies the highest bin
    freqs = [SoundFrequency("p", 10)]
    col = QuintileColumn.from_frequencies(freqs, n_predictors=10)
    assert any(s == "p" for s in col.rows)


def test_example_subsampling_config() -> None:
    # default settings: 10 predictors, drop 10% each (§ Computing Fuzzy Reconstructions)
    cfg = SubsamplingConfig()
    assert cfg.n_predictors == 10
    assert cfg.drop_fraction == 0.1


def test_example_reconstruction_result() -> None:
    # correct = certain AND matches expert
    form = FuzzyProtoForm(segments=["p", "a", "t"])
    res = ReconstructionResult(cognate_set_id=1, fuzzy_form=form,
                                expert_form=["p", "a", "t"])
    assert res.is_correct()

    # uncertain form is never "correct"
    form2 = FuzzyProtoForm(segments=["p", "a|i", "t"])
    res2 = ReconstructionResult(cognate_set_id=2, fuzzy_form=form2,
                                 expert_form=["p", "a", "t"])
    assert not res2.is_correct()


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SVM-based proto-form predictor (List 2022d) — implementation detail, not this paper's contribution
# uncovered: CLDF / Lexibank dataset schema — infrastructure; not the paper's core idea
# uncovered: EDICTOR web tool UI — JavaScript/HTML; no Python representation adds insight
# uncovered: multi-tiered / extended alignment representation — referenced as future work only
# uncovered: statistical significance tests — not performed in the paper
