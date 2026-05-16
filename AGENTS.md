# Agent Guidance

## Repo structure

135 Python concept files organized into nine subdirectories by research area:

```
computation/        neural-networks/    interpretability/   complex-systems/
symbolic-ai/        language/           neuromorphic/       meta-learning/
agents/
```

Each file is named `concepts_<slug>_<year>.py` and implements the core concepts from
one paper as annotated Python dataclasses and functions. Files are learning artifacts,
not runnable tools.

## Finding things

**By topic**: Read the `README.md` in the relevant subdirectory. Each README describes
the intellectual territory, names 2–3 entry-point papers, sketches the internal arc, and
points to related areas. Use these to orient before scanning filenames.

**By paper**: Filenames encode author keywords and year — `concepts_backprop_gradient_1986.py`,
`concepts_turing_computable_1936.py`. Match the year or a keyword from the paper title.

**By concept**: The `# ── Section ─────` dividers inside each file label conceptual
groupings. If you know the concept name (e.g. "Boltzmann distribution", "residual stream",
"means-ends analysis"), grep for it across the relevant directory.

**Cross-area concepts**: Some concepts span directories. Key bridges:
- Biological plausibility → `neural-networks/` and `neuromorphic/`
- In-context learning → `language/` (empirical) and `meta-learning/` (theoretical)
- Agent planning → `agents/` (learned) and `symbolic-ai/` (symbolic)
- Emergent computation → `complex-systems/` and `computation/`

## Area README conventions

Each subdirectory README must follow this structure — maintain it when adding new areas:

1. **One-paragraph description** — the intellectual question, year span, and how it
   fits in the broader repo
2. **Where to start** — 2–3 entry-point papers, named by author and year, each with a
   one-line reason
3. **How the papers relate** — 2–4 sentences on internal arc or cluster structure
4. **Related areas** — 2–3 cross-directory pointers with the direction of dependency

Do **not** list filenames or duplicate docstring content in area READMEs. Papers are
referenced by author/year only (e.g. "Turing (1936)"). The goal is orientation, not
indexing.

The root `README.md` notable-files list is the one exception: entries there use the
exact title string from the file's docstring, in quotes, as a hyperlink to the file.
Pull the title verbatim from the first two lines of the docstring rather than paraphrasing.

## Adding a new concept file

1. Place it in the most specific matching area directory.
2. If no area fits, consider whether a new subdirectory is warranted (discuss first).
3. Follow the file structure in `PYTHON_CONCEPTS.md`.
4. Update the area `README.md` if the new paper shifts the arc or adds a notable entry point.
5. Run `./check.sh` to confirm mypy and pytest pass.

## Adding a new area directory

1. Create the directory with a clear, non-jargon name (see existing names for style).
2. Write a `README.md` following the four-section structure above.
3. Update the area list in this file and in the root `README.md`.
4. Update `check.sh` if the glob pattern needs changing (currently `*/concepts_*.py`
   covers all one-level-deep subdirectories).

## Checks

```bash
./check.sh    # mypy --strict + pytest over all */concepts_*.py
```

All concept files must pass `mypy --strict` and have at least one `test_example_*`
function collected by pytest. See `PYTHON_CONCEPTS.md` for full authoring conventions.
