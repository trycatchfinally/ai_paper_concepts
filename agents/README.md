# agents/

How do systems act effectively in the world over time? This directory covers two
converging tracks: learned world models for reinforcement learning (2018–2023) and
LLM-based reasoning agents (2022–2023). Both ask how an agent can plan, reflect, and
use tools — one through latent imagination, the other through language.

## Where to start

- **Ha & Schmidhuber, World Models (2018)** — learning a compressed latent model of the
  environment (VAE + MDN-RNN) and planning inside it; the template for Dreamer and its
  successors
- **Hafner et al., Dreamer (2019)** — latent imagination: backpropagating through a
  learned world model to train an agent entirely in its own head
- **Yao et al., ReAct (2022)** — interleaving reasoning traces and actions in LLMs;
  the foundational pattern for LLM-based agents that use tools

## How the papers relate

The papers form three threads that converge toward current agent architectures.

The **world models track** runs World Models (2018) → Planet (2019) → Dreamer (2019) →
DreamerV2 (2020) → DreamerV3 (2023), branching into TDMPC (2022), IRIS (2023), and TWM
(2023). All are about learning a latent dynamics model and planning within it. Critiques
of World Models (Xing et al., 2025) evaluates where these systems still fall short.

The **LLM reasoning track** (2022–2023) covers ReAct, Tree-of-Thoughts, Reflexion,
Self-RAG, Toolformer, Voyager, MemGPT, and generative agents — systems that use language
models as the core reasoning engine, augmented with tools, memory, and self-reflection.
JEPA (LeCun, 2022) and the Alberta Plan (Sutton et al., 2022) are theoretical position
papers bridging both tracks.

The **hierarchical RL and intrinsic motivation** thread provides the older background:
Schultz, Dayan & Montague (1997) established that dopamine encodes temporal-difference
prediction errors — the biological grounding for reward learning — and Kulkarni et al.'s
hDQN (2016) showed how hierarchical goals and intrinsic motivation can be combined in
deep RL, a stepping stone between flat Q-learning and the option-style abstractions used
in planning agents.

## Related areas

- **neural-networks/** — world models are deep neural networks; backprop is the training
  substrate for the entire world models track
- **language/** — LLM-based agents build on the large language models covered in
  language/; GPT-3 and chain-of-thought are direct prerequisites
- **meta-learning/** — in-context learning and few-shot adaptation are used extensively
  in LLM-based agent architectures
