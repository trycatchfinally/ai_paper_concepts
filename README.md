# AI Paper Concepts

A collection of ~563 Python files, each implementing the core concepts from a
selected paper in AI, computation, linguistics, or the history of science. The
files are learning artifacts, not runnable tools: inline comments connect Python
identifiers to paper terminology and section references so the code and the
original text can be read in parallel.

## What's in here

Files are organized into twelve subdirectories by research area:

- [`agents/`](agents/) — RL foundations (DQN, PPO, TD-learning, AlphaGo), intrinsic motivation, multi-agent RL, hierarchical RL, LLM agents (ReAct, Toolformer, WebGPT)
  - [Mnih et al. (2015) — "Human-Level Control through Deep Reinforcement Learning"](agents/concepts_dqn_atari_2015.py) — deep Q-network learns Atari games from raw pixels; unified the perception and control pipelines
- [`alignment/`](alignment/) — adversarial robustness, RLHF, constitutional AI, reward modeling, goal misgeneralization, evaluation benchmarks (MMLU, BigBench, ARC-AGI)
  - [Bai et al. (2022) — "Constitutional AI: Harmlessness from AI Feedback"](alignment/concepts_constitutional_ai_2022.py) — self-critique with a written constitution replaces human labelers for harmlessness training
- [`ancient-science/`](ancient-science/) — ancient astronomy and calendars (Babylonian, Maya, Easter Island, Pacific), hydraulic engineering (Roman aqueducts, Mesopotamian irrigation, Persian qanats), navigation, oral tradition and knowledge transmission
  - [Mansfield & Wildberger (2017) — "Plimpton 322 is Babylonian Exact Sexagesimal Trigonometry"](ancient-science/concepts_plimpton_322_babylonian_trig_2017.py) — the 3,700-year-old tablet encodes a complete trigonometric table in exact ratios, predating Greek trig by over a millennium
- [`cognitive-science/`](cognitive-science/) — conditioning (Pavlov, Seligman), developmental psychology (Spelke, Baillargeon), mirror neurons, global workspace theory, curiosity and motivation, classical mnemonic systems
  - [Baars (1998) — "A Cognitive Theory of Consciousness"](cognitive-science/concepts_global_workspace_1998.py) — global workspace theory: consciousness as a broadcast medium binding specialized processors
- [`complex-systems/`](complex-systems/) — reaction-diffusion morphogenesis (Turing 1952), cellular automata (Conway, Langton, von Neumann), artificial life (Lenia, Flow Lenia); also ancient mechanical systems (Antikythera mechanism, al-Jazari, Hero of Alexandria, water clocks)
  - [Conway (1970) — "The Game of Life"](complex-systems/concepts_conway_life_1970.py) — universal computation from three local rules; the canonical demonstration of emergence
- [`computation/`](computation/) — Lovelace, Turing, Church, Shannon, Gödel; also ancient mathematical traditions (Babylonian sexagesimal, Mesopotamian algorithms, khipu, cuneiform origins of writing)
  - [Lovelace (1843) — "Sketch of the Analytical Engine Invented by Charles Babbage"](computation/concepts_analytical_engine_lovelace_1843.py) — conditionals, loops, and the first published algorithm
  - [Turing (1936) — "On Computable Numbers, with an Application to the Entscheidungsproblem"](computation/concepts_turing_computable_1936.py) — Turing machines, standard descriptions, description numbers, and the Universal Machine
  - [Shannon (1948) — "A Mathematical Theory of Communication"](computation/concepts_shannon_information_1948.py) — entropy, channel capacity, source coding
- [`interpretability/`](interpretability/) — transformer circuits, sparse autoencoders, mechanistic interpretability (2020–2024)
  - [Bricken, Templeton et al. (2023) — "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"](interpretability/concepts_sparse_autoencoder_monosemanticity_2023.py) — sparse autoencoders recover interpretable, monosemantic features from superposed representations
- [`language/`](language/) — transformers, BERT, chain-of-thought, mixture-of-experts, retrieval-augmented generation; also ancient and classical linguistics (Pāṇini, Tolkāppiyam, oracle bones, Proto-Italic reconstruction)
  - [Devlin et al. (2018) — "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"](language/concepts_bert_pretraining_2018.py) — masked language modeling and next-sentence prediction; the pretraining paradigm
  - [Wei et al. (2022) — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"](language/concepts_chain_of_thought_2022.py) — intermediate reasoning steps as prompts unlock multi-step problem solving in LLMs
- [`meta-learning/`](meta-learning/) — multitask learning, generalist agents (Gato), in-context learning, gradient interference and negative transfer
  - [Finn, Abbeel & Levine (2017) — "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks"](meta-learning/concepts_maml_meta_learning_2017.py) — gradient-based meta-learning that finds an initialization enabling fast few-shot adaptation to new tasks
- [`neural-networks/`](neural-networks/) — McCulloch-Pitts to backprop, continual learning (EWC, progressive networks), generative models (GANs, VAEs, diffusion), self-supervised learning, predictive coding
  - [McCulloch and Pitts (1943) — "A Logical Calculus of the Ideas Immanent in Nervous Activity"](neural-networks/concepts_mcculloch_pitts_neuron_1943.py) — the first formal neuron model
  - [Minsky and Papert (1969) — "Perceptrons: An Introduction to Computational Geometry"](neural-networks/concepts_perceptron_geometry_1969.py) — linear separability and the limits of single-layer networks
  - [Rumelhart, Hinton & Williams (1986) — "Learning Representations by Back-Propagating Errors"](neural-networks/concepts_backprop_gradient_1986.py) — backpropagation through multi-layer networks; the algorithm that made deep learning possible
- [`neuromorphic/`](neuromorphic/) — neuromorphic engineering, spiking neural networks, analog VLSI, Intel Loihi (1990–2021)
  - [Mead (1990) — "Neuromorphic Electronic Systems"](neuromorphic/concepts_neuromorphic_analog_1990.py) — analog VLSI circuits that mimic neural dynamics; coined "neuromorphic" and launched the field
- [`symbolic-ai/`](symbolic-ai/) — classical planning (STRIPS, HTN, GraphPlan), constraint satisfaction, knowledge representation, non-monotonic reasoning, neuro-symbolic integration
  - [Fikes and Nilsson (1971) — "STRIPS: A New Approach to the Application of Theorem Proving to Problem Solving"](symbolic-ai/concepts_strips_planning_1971.py) — the first formal AI planning language; precondition/add/delete list representation still underlies PDDL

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
