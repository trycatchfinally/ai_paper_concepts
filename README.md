# AI Paper Concepts

A collection of ~135 Python files, each implementing the core concepts from a
selected paper in AI, computation, linguistics, or the history of science. The
files are learning artifacts, not runnable tools: inline comments connect Python
identifiers to paper terminology and section references so the code and the
original text can be read in parallel.

## What's in here

Broad areas covered include:

- **Foundations of computation** — Turing machines, McCulloch-Pitts neurons,
  Boltzmann machines, cellular automata, Wolfram universality
- **Classical AI** — GPS means-ends analysis, ELIZA, situation calculus,
  semantic networks, production systems, non-monotonic reasoning
- **Information theory and NLP** — Shannon entropy, early machine translation
  (Bar-Hillel, Weaver), Chomsky's formal grammars, ATN parsers, Transformer
  circuits, BERT, GPT-3
- **Learning algorithms** — backpropagation, Hopfield networks, MAML,
  prototypical networks, reinforcement learning (DreamerV3, TDMPC)
- **Mechanistic interpretability** — sparse autoencoders, superposition,
  circuit discovery (IOI, ACDC)

## A few notable files

| File | Paper |
|------|-------|
| `concepts_turing_computable_1936.py` | Turing (1936) — "On Computable Numbers": Turing machines, standard descriptions, description numbers, and the Universal Machine |
| `concepts_mcculloch_pitts_neuron_1943.py` | McCulloch & Pitts (1943) — "A Logical Calculus of the Ideas Immanent in Nervous Activity": the first formal neuron model |
| `concepts_analytical_engine_lovelace_1843.py` | Lovelace (1843) — Notes on the Analytical Engine: conditionals, loops, and the first published algorithm |
| `concepts_shannon_information_1948.py` | Shannon (1948) — "A Mathematical Theory of Communication": entropy, channel capacity, source coding |
| `concepts_backprop_gradient_1986.py` | Rumelhart, Hinton & Williams (1986) — "Learning Representations by Back-Propagating Errors" |
| `concepts_perceptron_geometry_1969.py` | Minsky & Papert (1969) — *Perceptrons*: linear separability and the limits of single-layer networks |
| `concepts_bert_pretraining_2018.py` | Devlin et al. (2018) — BERT: masked language modeling and next-sentence prediction |
| `concepts_sparse_autoencoder_monosemanticity_2023.py` | Bricken et al. (2023) — monosemanticity and sparse autoencoders for mechanistic interpretability |
| `concepts_chain_of_thought_2022.py` | Wei et al. (2022) — chain-of-thought prompting |

## Setup

Dependencies (mypy, pytest, numpy) are declared in `pyproject.toml`. Create the
venv and install them with:

```bash
python3 -m venv venv
venv/bin/pip install mypy pytest numpy
```

To run type-checking and tests against all concept files:

```bash
./check.sh
```

`check.sh` runs `mypy --strict` followed by `pytest` over all `concepts_*.py`
files using the venv binaries directly, so activating the venv is not required.

## File naming

```
concepts_<slug>_<year>.py
```

Each file starts with a docstring citing the paper, followed by annotated
dataclasses and functions that implement the paper's key structures. An
`# ── Uncovered ──` section at the bottom notes which parts of the paper were
intentionally left out and why.
