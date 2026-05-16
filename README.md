# AI Paper Concepts

A collection of ~135 Python files, each implementing the core concepts from a
selected paper in AI, computation, linguistics, or the history of science. The
files are learning artifacts, not runnable tools: inline comments connect Python
identifiers to paper terminology and section references so the code and the
original text can be read in parallel.

## What's in here

Files are organized into nine subdirectories by research area:

- **`computation/`** — foundations: Turing, Shannon, Lovelace, Dijkstra, Carroll, Wolfram, Gödel
- **`symbolic-ai/`** — GPS, ELIZA, frames, scripts, situation calculus, semantic nets, non-monotonic reasoning
- **`neural-networks/`** — McCulloch-Pitts, backprop, Hopfield, Boltzmann, perceptron, Hebbian learning
- **`language/`** — Chomsky, Bar-Hillel, Weaver, ATN parsers, BERT, GPT-3, scaling laws, chain-of-thought
- **`interpretability/`** — sparse autoencoders, superposition, circuits, ACDC, IOI, grokking
- **`neuromorphic/`** — spiking neural networks, Loihi, TrueNorth, memristors
- **`complex-systems/`** — Conway, Langton, Lenia, reaction-diffusion, self-organization, morphogenesis
- **`agents/`** — Dreamer, TDMPC, ReAct, Toolformer, Voyager, generative agents, world models
- **`meta-learning/`** — MAML, prototypical networks, few-shot learning, in-context learning

## A few notable files

| File | Paper |
|------|-------|
| File | Paper |
|------|-------|
| `computation/concepts_turing_computable_1936.py` | Turing (1936) — "On Computable Numbers": Turing machines, standard descriptions, description numbers, and the Universal Machine |
| `computation/concepts_analytical_engine_lovelace_1843.py` | Lovelace (1843) — Notes on the Analytical Engine: conditionals, loops, and the first published algorithm |
| `computation/concepts_shannon_information_1948.py` | Shannon (1948) — "A Mathematical Theory of Communication": entropy, channel capacity, source coding |
| `neural-networks/concepts_mcculloch_pitts_neuron_1943.py` | McCulloch & Pitts (1943) — "A Logical Calculus of the Ideas Immanent in Nervous Activity": the first formal neuron model |
| `neural-networks/concepts_backprop_gradient_1986.py` | Rumelhart, Hinton & Williams (1986) — "Learning Representations by Back-Propagating Errors" |
| `neural-networks/concepts_perceptron_geometry_1969.py` | Minsky & Papert (1969) — *Perceptrons*: linear separability and the limits of single-layer networks |
| `language/concepts_bert_pretraining_2018.py` | Devlin et al. (2018) — BERT: masked language modeling and next-sentence prediction |
| `language/concepts_chain_of_thought_2022.py` | Wei et al. (2022) — chain-of-thought prompting |
| `interpretability/concepts_sparse_autoencoder_monosemanticity_2023.py` | Bricken et al. (2023) — monosemanticity and sparse autoencoders for mechanistic interpretability |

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

`check.sh` runs `mypy --strict` followed by `pytest` over all `*/concepts_*.py`
files using the venv binaries directly, so activating the venv is not required.

## File naming

```
<area>/concepts_<slug>_<year>.py
```

Each file starts with a docstring citing the paper, followed by annotated
dataclasses and functions that implement the paper's key structures. An
`# ── Uncovered ──` section at the bottom notes which parts of the paper were
intentionally left out and why.
