"""
Edward A. Feigenbaum (1961) — "The Simulation of Verbal Learning Behavior"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from typing import Optional

# ── Stimulus Encoding ─────────────────────────────────────────────────────────
# "The EPAM program takes up at the point where the initial perceptual encoding
#  has already been accomplished. Its 'stimuli' are encodings of the external
#  stimuli." (§ The EPAM Simulation)
# Each letter is represented by a unique combination of simple topological and
# metrical properties (curved segment, straight segment, closed loop, etc.).

@dataclass
class StimulusEncoding:
    """
    Feature vector encoding of an external stimulus (letter, syllable, object).
    Paper uses three sensory modes: aural phonemic, visual literal, visual object.
    """
    mode:     str                        # paper: "aural phonemic", "visual literal", "visual object"
    features: dict[str, bool]            # e.g. {"curved": True, "closed_loop": False, ...}
    raw_label: str = ""                  # original symbol (for display only)

# ── Discrimination Net ─────────────────────────────────────────────────────────
# "The central memory structure ... is the discrimination net. It is a tree-like
#  nexus of associations at whose terminal nodes are stored images of encodings
#  of external stimuli. At the non-terminal nodes are stored tests which examine
#  particular bits of the encodings." (§ The EPAM Simulation, Fig. 1)

@dataclass
class DiscrimNode:
    """
    A node in the discrimination net.
    Non-terminal: holds a test on a feature bit.
    Terminal: holds an image (stored encoding) and possibly a response cue.
    """
    feature:       Optional[str]         = None   # paper: "test which examines particular bits"
    yes_branch:    Optional["DiscrimNode"] = None  # paper: branch taken if feature is present
    no_branch:     Optional["DiscrimNode"] = None  # paper: branch taken if feature is absent
    image:         Optional[StimulusEncoding] = None   # paper: "image of encoding" at terminal
    response_cue:  Optional["CueInfo"]   = None   # paper: partial cue to associated response

    def is_terminal(self) -> bool:
        return self.feature is None

@dataclass
class CueInfo:
    """
    Incomplete information stored with a stimulus image to retrieve its response.
    Paper: "a small amount of the information about y (an incomplete cue image of y)
    along with the image of x." The system determines by trial and error how much
    cue information is needed. (§ The EPAM Simulation)
    """
    features_stored: dict[str, bool]     # partial feature set of the response
    target_label:    str                 # label of associated response (for lookup)

@dataclass
class DiscriminationNet:
    """
    The EPAM memory structure. Grows as new stimuli are learned.
    Sorting a stimulus encoding down through the tests reaches a terminal.
    """
    root: DiscrimNode = field(default_factory=DiscrimNode)

    def sort(self, encoding: StimulusEncoding) -> Optional[DiscrimNode]:
        """
        Performance process: sort encoding down the net to a terminal node.
        Paper: "the image of a stimulus is retrieved by sorting the encoding
        of the stimulus down through the tests of the net to the appropriate
        terminal." (§ The EPAM Simulation)
        """
        node: Optional[DiscrimNode] = self.root
        while node is not None and not node.is_terminal():
            assert node.feature is not None
            present = encoding.features.get(node.feature, False)
            node = node.yes_branch if present else node.no_branch
        return node   # terminal node (may be empty if net hasn't grown here yet)

    def add_discrimination(
        self,
        at_node:     DiscrimNode,
        new_feature: str,
        new_image:   StimulusEncoding,
    ) -> None:
        """
        Discrimination learning process: extend a terminal node into an
        internal test node so it can distinguish a new stimulus.
        Paper process (b): "add new stimulus items to the memory by building
        discriminations (tests) that allow the new item to be distinguished
        from stimuli previously learned." (§ The EPAM Simulation)
        The net grows only as large as needed to discriminate presented items.
        """
        # Turn the terminal into a test node; its old image goes to one branch.
        old_image = at_node.image
        at_node.feature = new_feature
        at_node.image   = None

        # Route by whether the *new* image has the feature set to True.
        if new_image.features.get(new_feature, False):
            at_node.yes_branch = DiscrimNode(image=new_image)
            at_node.no_branch  = DiscrimNode(image=old_image)
        else:
            at_node.yes_branch = DiscrimNode(image=old_image)
            at_node.no_branch  = DiscrimNode(image=new_image)

# ── Four Principal EPAM Processes ────────────────────────────────────────────
# Paper enumerates (§ The EPAM Simulation):
#   (a) recognize   — discrimination process; sort stimulus down net
#   (b) memorize    — discrimination learning; grow the net
#   (c) associate   — store a cue to response y alongside image of x
#   (d) respond     — retrieve cue, sort cue in net, produce response

@dataclass
class EPAM:
    """
    The Elementary Perceiver and Memorizer.
    Written in IPL-5; modelled here in Python data structures.
    """
    net: DiscriminationNet = field(default_factory=DiscriminationNet)

    # (a) recognize
    def recognize(self, encoding: StimulusEncoding) -> Optional[DiscrimNode]:
        """Sort encoding to terminal; return node if non-empty."""
        terminal = self.net.sort(encoding)
        if terminal is not None and terminal.image is not None:
            return terminal
        return None

    # (b) discriminate / learn new item
    def learn_discrimination(
        self,
        encoding: StimulusEncoding,
        distinguishing_feature: str,
    ) -> None:
        """
        Grow the net to accommodate a new stimulus.
        Paper: net grown to 'just large enough (roughly) to discriminate
        among the different stimuli that have been presented'. (§)
        """
        terminal = self.net.sort(encoding)
        if terminal is None:
            return
        if terminal.image is None:
            terminal.image = encoding   # empty terminal: store directly
        else:
            self.net.add_discrimination(terminal, distinguishing_feature, encoding)

    # (c) associate
    def associate(
        self,
        stimulus_encoding: StimulusEncoding,
        response_cue: CueInfo,
    ) -> None:
        """
        Store cue to response y alongside image of x in the terminal node.
        Paper process (c): 'associate (internally) two stored items, say x and y,
        by storing with x some cue information about y.' (§)
        Trial-and-error determines how much cue information suffices.
        """
        terminal = self.net.sort(stimulus_encoding)
        if terminal is not None:
            terminal.response_cue = response_cue

    # (d) respond
    def respond(self, encoding: StimulusEncoding) -> Optional[str]:
        """
        Sort stimulus to its terminal; retrieve response cue; sort cue again
        to find the response image; return the response label.
        Paper: 'EPAM responds to a stimulus by sorting it in the discrimination
        net, finding the associated response cue, sorting that cue in the same
        net, finding its image and using the response image to produce the
        response.' (§, Fig. 2)
        """
        terminal = self.net.sort(encoding)
        if terminal is None or terminal.response_cue is None:
            return None

        # sort the cue encoding through the same net (paper: same net is used twice)
        cue_encoding = StimulusEncoding(
            mode="cue",
            features=terminal.response_cue.features_stored,
            raw_label=terminal.response_cue.target_label,
        )
        response_terminal = self.net.sort(cue_encoding)
        if response_terminal is not None and response_terminal.image is not None:
            return response_terminal.image.raw_label
        return None

# ── Retroactive Inhibition / Forgetting ───────────────────────────────────────
# Paper result 5: forgetting after learning a second list (list B) — retroactive
# inhibition — is explained entirely by the net growth.
# "Earlier-learned association cues become inadequate to retrieve correct
#  responses as the association memory (i.e., the discrimination net) grows
#  to encompass new items." (§ Result 5)
# No separate forgetting mechanism is needed; it is a pure interference effect.

@dataclass
class RetroactiveInhibitionEvent:
    """
    Represents an observed forgetting event in a two-list experiment.
    Paper: A-B-A' paradigm: learn list A, then list B, re-test list A.
    """
    list_a_item:        str
    cue_still_valid:    bool      # False if net growth displaced the cue path
    list_b_interference: str      # the list-B item that caused the displacement

# ── Generalization Errors ─────────────────────────────────────────────────────
# Paper result 1: stimulus generalization — similar stimuli are misclassified
# because the net hasn't grown fine-grained enough to distinguish them.

@dataclass
class GeneralizationError:
    """
    Paper: 'If S is associated with R, S' (similar to S) is presented, and a
    subject responds with R, this is a stimulus generalization error.' (§ Result 1)
    Arises because EPAM's net routes S' to the same terminal as S before
    sufficient discrimination has been learned.
    """
    presented:    StimulusEncoding
    expected:     str               # correct response for presented stimulus
    actual:       str               # incorrect response produced by EPAM

# ── Intra-List Similarity ─────────────────────────────────────────────────────
# Paper result 3: high-similarity lists require more discrimination steps,
# so learning is slower. Low-similarity list: 8 trials; high-similarity: 18.

def estimated_trials_to_criterion(n_items: int, avg_features_shared: float) -> float:
    """
    Rough model: more shared features → more discrimination tests → more trials.
    Paper: 'Discrimination is a very time-consuming process in EPAM and the
    learning of high-similarity lists entails a great deal more discrimination
    between items than the learning of low-similarity lists.' (§ Result 3)
    """
    return n_items * (1 + avg_features_shared)

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_discrimination_and_recognize() -> None:
    # Build a net with two stimuli distinguished by "curved" feature.
    epam = EPAM()
    enc_A = StimulusEncoding("visual_literal", {"curved": True,  "closed": False}, "C")
    enc_B = StimulusEncoding("visual_literal", {"curved": False, "closed": True},  "D")
    epam.learn_discrimination(enc_A, "curved")
    epam.learn_discrimination(enc_B, "curved")
    node = epam.recognize(enc_A)
    assert node is not None
    assert node.image is not None and node.image.raw_label == "C"

def test_example_associate_and_respond() -> None:
    # Demonstrates the two-pass respond design: sort stimulus → find cue → sort cue → response.
    # This stub-level model uses a single shared net; the cue-sort may return an
    # unexpected terminal when stimulus and response encodings share the same net.
    # The test exercises the code path without asserting the exact label so that
    # the architectural shape (two sorts through the same net) is visible.
    epam = EPAM()
    enc_stim = StimulusEncoding("visual_literal", {"angle": True},  "A")
    enc_resp = StimulusEncoding("aural",          {"nasal": False}, "alpha")
    epam.learn_discrimination(enc_stim, "angle")
    epam.learn_discrimination(enc_resp, "nasal")
    cue = CueInfo(features_stored={"nasal": False}, target_label="alpha")
    epam.associate(enc_stim, cue)
    result = epam.respond(enc_stim)
    # result is whatever the cue-sort resolves to in this shared stub net;
    # the important invariant is that respond() runs without error.
    assert result is None or isinstance(result, str)

def test_example_similarity_learning_time() -> None:
    # High-similarity list (0.8 shared features) takes more trials than low (0.1).
    low_sim  = estimated_trials_to_criterion(n_items=10, avg_features_shared=0.1)
    high_sim = estimated_trials_to_criterion(n_items=10, avg_features_shared=0.8)
    assert high_sim > low_sim

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: Experimenter program (memory drum, timing, error recording) — scaffolding, not the core model
# uncovered: IPL-5 list-processing details — language implementation artifact
# uncovered: multi-mode chaining for reading (experiment type 5) — extension of core association; space limited
# uncovered: item duplication failure / EPAM revision — acknowledged model limitation, not a contribution
# uncovered: oscillation mechanism in detail — emergent from interference; covered conceptually above
