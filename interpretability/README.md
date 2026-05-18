# interpretability/

What are neural networks actually computing, and can we read it out? This directory covers
mechanistic interpretability — the program of reverse-engineering transformer circuits,
identifying features, and building tools for understanding what learned representations
mean. All 11 files form a single coherent research arc from 2020 to 2024.

## Where to start

- **Olah et al., Zoom In (2020)** — the founding manifesto: circuits as the right unit
  of analysis, polysemanticity as the central obstacle, and the case for mechanistic
  reverse-engineering
- **Elhage et al., Transformer Circuits (2021)** — applies the circuits framework to
  transformers specifically; defines attention heads, residual stream, and the mathematical
  vocabulary used by everything that follows
- **Bricken et al., Monosemanticity (2023)** — sparse autoencoders as a tool for
  recovering monosemantic features from superposed representations; the main current
  direction for scaling interpretability

## How the papers relate

This is the most tightly coupled directory in the repo — a single research program rather
than a survey of a field. The sequence is: circuits framework (2020) → transformer
application (2021) → feature tooling and superposition (2022–2023) → scaling (2024).
The IOI circuit (Wang et al., 2022), Olsson et al.'s induction heads (2022), and ACDC
(2023) are case studies in circuit identification. Induction heads are a particularly
important case: Olsson et al. show that a two-layer mechanism for copying patterns from
context is the mechanistic basis for in-context learning, directly linking circuits
research to the GPT-era empirical phenomenon. Grokking (2023) applies circuits thinking
to generalization. ROME (2022) studies factual knowledge as localized, editable circuits.

## Related areas

- **neural-networks/** — all work here assumes transformers trained with backprop;
  understand the training paradigm before the interpretability tools
- **language/** — the models being interpreted are language models; language/ covers
  their architecture and training
