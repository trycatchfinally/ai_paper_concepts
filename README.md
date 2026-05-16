# AI Paper Concepts

A collection of ~135 Python files, each implementing the core concepts from a
selected paper in AI, computation, linguistics, or the history of science. The
files are learning artifacts, not runnable tools: inline comments connect Python
identifiers to paper terminology and section references so the code and the
original text can be read in parallel.

## What's in here

Files are organized into nine subdirectories by research area:

- [`computation/`](computation/) — foundations: Turing, Shannon, Lovelace, Dijkstra, Carroll, Wolfram, Gödel
- [`symbolic-ai/`](symbolic-ai/) — GPS, ELIZA, frames, scripts, situation calculus, semantic nets, non-monotonic reasoning
- [`neural-networks/`](neural-networks/) — McCulloch-Pitts, backprop, Hopfield, Boltzmann, perceptron, Hebbian learning
- [`language/`](language/) — Chomsky, Bar-Hillel, Weaver, ATN parsers, BERT, GPT-3, scaling laws, chain-of-thought
- [`interpretability/`](interpretability/) — sparse autoencoders, superposition, circuits, ACDC, IOI, grokking
- [`neuromorphic/`](neuromorphic/) — spiking neural networks, Loihi, TrueNorth, memristors
- [`complex-systems/`](complex-systems/) — Conway, Langton, Lenia, reaction-diffusion, self-organization, morphogenesis
- [`agents/`](agents/) — Dreamer, TDMPC, ReAct, Toolformer, Voyager, generative agents, world models
- [`meta-learning/`](meta-learning/) — MAML, prototypical networks, few-shot learning, in-context learning

## A few notable files

- [Lovelace (1843) — "Sketch of the Analytical Engine Invented by Charles Babbage"](computation/concepts_analytical_engine_lovelace_1843.py)
  - conditionals, loops, and the first published algorithm
- [Turing (1936) — "On Computable Numbers, with an Application to the Entscheidungsproblem"](computation/concepts_turing_computable_1936.py)
  - Turing machines, standard descriptions, description numbers, and the Universal Machine
- [McCulloch and Pitts (1943) — "A Logical Calculus of the Ideas Immanent in Nervous Activity"](neural-networks/concepts_mcculloch_pitts_neuron_1943.py)
  - the first formal neuron model
- [Shannon (1948) — "A Mathematical Theory of Communication"](computation/concepts_shannon_information_1948.py)
  - entropy, channel capacity, source coding
- [Minsky and Papert (1969) — "Perceptrons: An Introduction to Computational Geometry"](neural-networks/concepts_perceptron_geometry_1969.py)
  - linear separability and the limits of single-layer networks
- [Rumelhart, Hinton & Williams (1986) — "Learning Representations by Back-Propagating Errors"](neural-networks/concepts_backprop_gradient_1986.py)
  - backpropagation through multi-layer networks; the algorithm that made deep learning possible
- [Devlin et al. (2018) — "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"](language/concepts_bert_pretraining_2018.py)
  - masked language modeling and next-sentence prediction; the pretraining paradigm
- [Wei et al. (2022) — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"](language/concepts_chain_of_thought_2022.py)
  - intermediate reasoning steps as prompts unlock multi-step problem solving in LLMs
- [Bricken, Templeton et al. (2023) — "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"](interpretability/concepts_sparse_autoencoder_monosemanticity_2023.py)
  - sparse autoencoders recover interpretable, monosemantic features from superposed representations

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

```text
<area>/concepts_<slug>_<year>.py
```

Each file starts with a docstring citing the paper, followed by annotated
dataclasses and functions that implement the paper's key structures. An
`# ── Uncovered ──` section at the bottom notes which parts of the paper were
intentionally left out and why.
