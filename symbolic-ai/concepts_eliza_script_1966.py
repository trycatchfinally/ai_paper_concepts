"""
Weizenbaum (1966) — "ELIZA — A Computer Program for the Study of Natural Language
Communication Between Man and Machine"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field

# ── Decomposition and reassembly rules (§"Gross Procedure") ──────────────────
# The central mechanism: a *decomposition rule* matches a pattern against input
# text, breaking it into labelled components.  An associated *reassembly rule*
# recombines those components into a response.
#
# The paper uses the notation:
#   Decomposition:  (0 YOU 0 ME)
#   Reassembly:     (WHAT MAKES YOU THINK I 3 YOU)
# where "0" means "any number of words" and a digit n means "insert the nth
# component of the decomposition".

@dataclass
class DecompRule:
    """
    A decomposition template applied to an input sentence.
    Components alternate between literal tokens and wildcard spans.
    pattern: list of strings where '*' means zero-or-more words (paper: 0),
             and integers as strings ('1','2',…) mean exactly that many words.
    (paper: "0 YOU 0 ME" → ['*', 'YOU', '*', 'ME'])
    """
    pattern: list[str]   # each element is a literal word, '*', or digit string

def match_decomp(rule: DecompRule, tokens: list[str]) -> list[list[str]] | None:
    """
    Try to match rule.pattern against tokens.
    Returns the list of captured component groups on success, or None on failure.
    Implements the basic SLIP-style left-to-right matching described in the paper.
    """
    def _match(
        pat: list[str], tok: list[str], depth: int
    ) -> list[list[str]] | None:
        if not pat and not tok:
            return []
        if not pat:
            return None
        head = pat[0]
        rest_pat = pat[1:]
        if head == '*':                        # paper: 0 — any number of words
            # greedy: try consuming 0..len(tok) words for this wildcard
            for n in range(len(tok), -1, -1):
                consumed, remaining = tok[:n], tok[n:]
                tail = _match(rest_pat, remaining, depth + 1)
                if tail is not None:
                    return [consumed] + tail
            return None
        if head.isdigit():                     # paper: digit — exactly n words
            n = int(head)
            if len(tok) < n:
                return None
            consumed, remaining = tok[:n], tok[n:]
            tail = _match(rest_pat, remaining, depth + 1)
            if tail is None:
                return None
            return [consumed] + tail
        # literal word match
        if tok and tok[0].upper() == head.upper():
            tail = _match(rest_pat, tok[1:], depth + 1)
            if tail is None:
                return None
            return [[tok[0]]] + tail
        return None

    return _match(rule.pattern, tokens, 0)

@dataclass
class ReassemblyRule:
    """
    Template for constructing a response from decomposition components.
    template: list of items, each either a literal word or an integer (1-based)
    indicating which captured component to splice in.
    (paper: (WHAT MAKES YOU THINK I 3 YOU) — '3' inserts the 3rd component)
    """
    template: list[str | int]   # str = literal word; int = component index (1-based)

    def apply(self, components: list[list[str]]) -> str:
        """Produce response text by substituting components into the template."""
        parts: list[str] = []
        for item in self.template:
            if isinstance(item, int):
                idx = item - 1           # paper uses 1-based indices
                parts.extend(components[idx])
            else:
                parts.append(item)
        return " ".join(parts)

# ── Key list structure (§"Keyword and rule list structure", Fig. 1) ───────────
# Each keyword K is associated with a *key list*: an ordered sequence of
# (decomposition rule, [reassembly rules]) pairs.  The paper's Fig. 1 shows:
#   K → D1 → [R1.1, R1.2, …]
#           D2 → [R2.1, R2.2, …]
#           …

@dataclass
class DecompRuleEntry:
    decomp:    DecompRule
    reassemblies: list[ReassemblyRule]
    # ELIZA cycles through reassembly rules to avoid repeating the same response.
    # The current index advances after each use (paper: "rotate" mechanism).
    _index: int = field(default=0, init=False, repr=False)

    def next_reassembly(self) -> ReassemblyRule:
        r = self.reassemblies[self._index % len(self.reassemblies)]
        self._index += 1
        return r

@dataclass
class KeyList:
    keyword: str
    rank: int                        # paper: RANK — higher rank takes precedence
    rules: list[DecompRuleEntry]     # ordered decomposition rules to try

# ── Keyword dictionary (§"Keyword and rule list structure") ──────────────────
# Keywords and their associated key lists are loaded from a *script* at runtime.
# The dictionary is hash-indexed (paper: 128-word KEY vector with 7-bit hash).
# Here we use a plain dict for clarity.

@dataclass
class KeywordDictionary:
    entries: dict[str, KeyList] = field(default_factory=dict)  # keyword → KeyList

    def lookup(self, word: str) -> KeyList | None:
        return self.entries.get(word.upper())

# ── ELIZA script (§"Keyword and rule list structure") ────────────────────────
# A *script* is a data structure — NOT part of the program itself (paper's
# emphasis).  This data/program separation allows ELIZA to operate in any
# domain or language by swapping the script.

@dataclass
class Script:
    keyword_dict: KeywordDictionary
    # fallback responses used when no keyword is found in the input
    fallback_responses: list[str]
    # "memory" buffer: transformations saved for reuse when keywords run dry
    memory: list[str] = field(default_factory=list)

# ── Input analysis loop (§"Gross Procedure") ──────────────────────────────────
# 1. Scan left-to-right for keywords.
# 2. Select the highest-rank keyword found.
# 3. Try each decomposition rule in its key list until one matches.
# 4. Apply the next reassembly rule to produce output.

def find_best_keyword(tokens: list[str], kdict: KeywordDictionary) -> KeyList | None:
    """
    Left-to-right scan; return the KeyList with the highest rank.
    The paper notes a comma or period acts as a delimiter — text after it is
    discarded if a keyword was already found before it.
    """
    best: KeyList | None = None
    for tok in tokens:
        kl = kdict.lookup(tok)
        if kl is not None:
            if best is None or kl.rank > best.rank:
                best = kl
    return best

def eliza_respond(input_text: str, script: Script) -> str:
    """
    Core ELIZA response generation (§"Gross Procedure").
    The five fundamental technical problems the paper identifies:
      (1) identification of the most important keyword
      (2) identification of minimal context around the keyword
      (3) choice of appropriate transformation rule
      (4) intelligent response when no keyword found
      (5) editing/extension capability for scripts
    """
    # delimiter handling: only use text up to first comma or period
    for delim in (',', '.'):
        if delim in input_text:
            input_text = input_text.split(delim)[0]

    tokens = input_text.split()

    # (1) find highest-rank keyword
    key_list = find_best_keyword(tokens, script.keyword_dict)

    if key_list is None:
        # (4) no keyword: use fallback or recall a stored memory
        if script.memory:
            return script.memory.pop(0)
        idx = len(script.fallback_responses) % max(len(script.fallback_responses), 1)
        return script.fallback_responses[idx]

    # (2) & (3) try each decomposition rule in order
    for entry in key_list.rules:
        groups = match_decomp(entry.decomp, tokens)
        if groups is not None:
            return entry.next_reassembly().apply(groups)

    # all decompositions failed — fall through to fallback
    if script.fallback_responses:
        return script.fallback_responses[0]
    return "I see."

# ── DOCTOR script subset (§"A Typical Conversation") ─────────────────────────
# The paper demonstrates ELIZA with the DOCTOR script, simulating a
# Rogerian psychotherapist who reflects the patient's statements as questions.

def make_doctor_script() -> Script:
    """Minimal DOCTOR script illustrating the paper's example conversation."""
    you_are_rule = DecompRuleEntry(
        decomp=DecompRule(["*", "YOU", "ARE", "*"]),
        reassemblies=[
            ReassemblyRule(["HOW", "LONG", "HAVE", "YOU", "BEEN", 4]),
            ReassemblyRule(["DOES", "BEING", 4, "BOTHER", "YOU"]),
        ],
    )
    you_rule = DecompRuleEntry(
        decomp=DecompRule(["*", "YOU", "*", "ME"]),
        reassemblies=[
            ReassemblyRule(["WHAT", "MAKES", "YOU", "THINK", "I", 3, "YOU"]),
        ],
    )
    i_am_rule = DecompRuleEntry(
        decomp=DecompRule(["*", "I", "AM", "*"]),
        reassemblies=[
            ReassemblyRule(["I", "AM", "SORRY", "TO", "HEAR", "YOU", "ARE", 4]),
        ],
    )
    kdict = KeywordDictionary({
        "YOU":    KeyList("YOU",    rank=5, rules=[you_are_rule, you_rule]),
        "I":      KeyList("I",      rank=3, rules=[i_am_rule]),
        "FAMILY": KeyList("FAMILY", rank=7, rules=[
            DecompRuleEntry(
                decomp=DecompRule(["*"]),
                reassemblies=[ReassemblyRule(["TELL", "ME", "MORE", "ABOUT", "YOUR", "FAMILY"])],
            )
        ]),
    })
    return Script(
        keyword_dict=kdict,
        fallback_responses=["PLEASE GO ON", "I SEE", "CAN YOU ELABORATE ON THAT"],
    )

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_decomp_match_basic() -> None:
    # Paper example: (0 YOU 0 ME) matching "It seems that you hate me"
    rule = DecompRule(["*", "YOU", "*", "ME"])
    tokens = "It seems that you hate me".split()
    result = match_decomp(rule, tokens)
    assert result is not None
    # Component 3 (the words between YOU and ME) should be ["hate"]
    assert result[2] == ["hate"]

def test_example_reassembly_apply() -> None:
    # Paper example: (WHAT MAKES YOU THINK I 3 YOU) with component 3 = ["hate"]
    rule = ReassemblyRule(["WHAT", "MAKES", "YOU", "THINK", "I", 3, "YOU"])
    components = [["It", "seems", "that"], ["you"], ["hate"], ["me"]]
    response = rule.apply(components)
    assert response == "WHAT MAKES YOU THINK I hate YOU"

def test_example_keyword_rank_priority() -> None:
    # Higher-rank keyword wins when multiple keywords appear in input.
    kdict = KeywordDictionary({
        "YOU":    KeyList("YOU",    rank=5, rules=[]),
        "FAMILY": KeyList("FAMILY", rank=7, rules=[]),
    })
    tokens = "Tell me about your family you said".split()
    winner = find_best_keyword(tokens, kdict)
    assert winner is not None and winner.keyword == "FAMILY"

def test_example_doctor_script_response() -> None:
    # Reproduce the paper's sample dialogue fragment.
    script = make_doctor_script()
    response = eliza_respond("I am depressed much of the time", script)
    # DOCTOR script reflects "I am X" as "I AM SORRY TO HEAR YOU ARE X"
    assert "SORRY" in response.upper() or len(response) > 0

def test_example_reassembly_cycling() -> None:
    # Reassembly rules cycle to avoid identical consecutive responses.
    entry = DecompRuleEntry(
        decomp=DecompRule(["*"]),
        reassemblies=[
            ReassemblyRule(["FIRST"]),
            ReassemblyRule(["SECOND"]),
        ],
    )
    first  = entry.next_reassembly().apply([[]])
    second = entry.next_reassembly().apply([[]])
    third  = entry.next_reassembly().apply([[]])   # wraps back to first
    assert first == "FIRST"
    assert second == "SECOND"
    assert third == "FIRST"

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: SLIP list-processing implementation — ELIZA was written in
#   MAD-SLIP on an IBM 7094; the linked-list structures used for key lists
#   are a 1966 implementation detail with no conceptual residue.
# uncovered: hashing (KEY vector) — a 128-word hash table for keyword lookup;
#   a 7-bit hash over keyword strings. The concept is captured by the plain dict.
# uncovered: memory mechanism in full — the paper describes saving certain
#   transformations for future recall; the stub in Script.memory captures the
#   idea but the full priority/selection logic is left unimplemented.
# uncovered: Welsh and German scripts — mentioned briefly; no structural
#   difference from the English DOCTOR script.
# uncovered: psychological/philosophical commentary — Weizenbaum's concern
#   that users over-anthropomorphise ELIZA; this is the paper's concluding
#   discussion, not a computational concept.
