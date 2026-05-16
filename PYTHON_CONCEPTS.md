# Python Concept Illustrations

Each file illustrates a paper's major contributions through Python code. These
are learning artifacts — they help build mental models of data structures,
computation, and architecture. They are not runnable tools.

## Conventions

**Location:** Files live in one of nine area subdirectories:
```
<area>/concepts_<slug>_<year>.py
```
Areas: `computation`, `symbolic-ai`, `neural-networks`, `language`,
`interpretability`, `neuromorphic`, `complex-systems`, `agents`, `meta-learning`.
The `concepts_` prefix and unique name allow pytest to collect files directly
without module name collisions.

**Terminology:** Mixed — modern Python identifiers, paper terms in inline comments.
For example, the paper's "m-configuration" becomes `state` in code, with a comment
noting the paper's name:

```python
@dataclass
class TuringMachine:
    state: str = "q1"   # paper: m-configuration; initial config is always q1 (§5)
    tape:  Tape = field(default_factory=Tape)
```

Avoid using archaic paper identifiers as Python names (e.g. `m_configuration`) — use
the modern equivalent and explain the mapping in a comment.

**Coverage:** All major concepts and contributions; no artificial limit on count.
For complex execution or simulation logic, commented-out pseudocode that still typechecks
is sufficient — correctness at runtime is not a requirement.

**Comments:** Inline annotations connecting identifiers to paper terminology and section
references. Use `# ── Section ─────` dividers to group related concepts; avoid markdown
`##` headings inside the file. Inline annotations are one-liners; multi-line blocks are
acceptable when quoting paper text or explaining a non-obvious constraint. This departs
from the global no-comments convention — note that at the top of the file.

**Packages:** stdlib + numpy allowed by default. For anything else, ask before using or
working around it — don't silently produce a "second-best" workaround.

**Type annotations:** Full, targeting `mypy --strict`.

**Formatting:** Add `# fmt: off` immediately after the module docstring to preserve
comment alignment throughout the file.

**Uncovered section:** Flat list of `# uncovered: concept — reason` lines at the end of
the file, making explicit what was intentionally left out and why.

## File structure

```python
"""
Author (year) — "Title"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

# ... concept definitions ...

# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_foo() -> None:
    # brief description of what this illustrates
    ...

# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: concept name — reason it was skipped
```

## Examples

Name test functions `test_example_*` so pytest collects them automatically.
Run `./check.sh` to verify all concept files.

Functions must parse and typecheck. They do not need to execute correctly — the goal
is that the code reads as a useful map of the paper's ideas, not that it produces
correct output.

## Depth calibration

- **Data structures, type definitions, key algorithms:** model in full — these are
  the point of the file.
- **Complex parsing, encoding/decoding helpers, simulation internals:** handwave with
  a stub or short pseudocode block if they are not the paper's main contribution.
  A `parse_foo(s: str) -> Bar: ...` placeholder is enough when parsing is not the idea.
- **Mathematical proofs, existence arguments, equivalence theorems:** leave uncovered
  with a note explaining why code doesn't add insight.

## Model and effort

**Model:** Sonnet. The task is synthesis — reading a paper, deciding what to model vs. stub, translating domain concepts to Python idioms — but it does not require Opus-level reasoning. Haiku lacks the judgment to make those calls well.

**Effort:** Standard (no extended thinking). The concepts.py workflow has clear output criteria (types check, examples pass, uncovered list is explicit), so extra reasoning budget rarely changes the result. Reserve extended thinking for papers where the core contribution is a non-obvious algorithm or proof structure that is genuinely hard to map to code.

## Running checks

```
./check.sh   # runs mypy --strict and pytest over all concepts files
```

Use the script rather than invoking mypy and pytest directly — a single named script
avoids repeated permission prompts for compound Bash commands.

## Example

`computation/concepts_turing_computable_1936.py` covers: tape model, complete configuration,
circle-free/circular distinction, Standard Description encoding, Description Number,
Universal Machine concept.
