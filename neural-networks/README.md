# neural-networks/

Can networks of simple units learn useful representations from data? This directory covers
the connectionist tradition from the first formal neuron model (McCulloch & Pitts, 1943)
through backpropagation (1986) to modern energy-based and Hebbian learning (2016–2024),
and to continual learning methods that prevent catastrophic forgetting (2018–2023).
It is the direct ancestor of contemporary deep learning.

## Where to start

- **McCulloch & Pitts (1943)** — the first mathematical neuron: a threshold logic unit
  that fires when its weighted inputs exceed a threshold; framed as logic, not biology
- **Rumelhart, Hinton & Williams (1986)** — backpropagation of errors through multi-layer
  networks; the algorithm that made deep learning possible
- **Hopfield (1982)** — associative memory as energy minimization; connects neural networks
  to statistical physics and motivates Boltzmann machines and modern dense associative memory

## How the papers relate

The historical arc has a clear pedagogical order: McCulloch-Pitts (1943) and Adaline
(Widrow & Hoff 1960) establish linear threshold units; Minsky & Papert (1969) prove the
limits of single-layer networks; Hopfield (1982) and the Boltzmann machine (Hinton &
Sejnowski 1983) introduce energy-based learning; backprop (1986) unlocks multi-layer
networks. The more recent papers (2016–2024) revisit Hebbian and contrastive learning
as biologically plausible alternatives, and the modern Hopfield network (2024) extends
associative memory to continuous, high-capacity settings. Du et al. (2022) survey the
perceptron-to-MLP arc through the lens of contemporary deep learning. Dynamic Routing
Networks (Cai et al. 2019) explore input-adaptive computation, routing each sample
through a different subgraph of branches at inference time.

A separate **continual learning** thread addresses catastrophic forgetting — gradient
descent's tendency to overwrite old knowledge when trained on new tasks. HAT (Serrà et
al. 2018) freezes task-specific binary masks over weights; A-GEM (Chaudhry et al. 2018)
constrains new-task gradients so they do not increase loss on an episodic memory of past
examples; Wang et al.'s 2023 survey taxonomizes eight continual learning scenarios and
the full space of regularization, replay, and architecture-based solutions.

## Related areas

- **neuromorphic/** — shares the biological plausibility question; spiking neural networks
  are an alternative computational substrate to rate-coded backprop networks
- **interpretability/** — all interpretability work here assumes transformers trained with
  backprop; this directory is the prerequisite
- **agents/** — world models (Dreamer, TDMPC) are deep neural networks; this is the
  substrate they build on
- **meta-learning/** — gradient-based meta-learning (MAML) is backprop applied at two levels
