# neural-networks/

Can networks of simple units learn useful representations from data? This directory covers
the connectionist tradition from the first formal neuron model (McCulloch & Pitts, 1943)
through backpropagation (1986) to modern energy-based and Hebbian learning (2016–2024).
It is the direct ancestor of contemporary deep learning.

## Where to start

- **McCulloch & Pitts (1943)** — the first mathematical neuron: a threshold logic unit
  that fires when its weighted inputs exceed a threshold; framed as logic, not biology
- **Rumelhart, Hinton & Williams (1986)** — backpropagation of errors through multi-layer
  networks; the algorithm that made deep learning possible
- **Hopfield (1982)** — associative memory as energy minimization; connects neural networks
  to statistical physics and motivates Boltzmann machines and modern dense associative memory

## How the papers relate

The arc has a clear pedagogical order. McCulloch-Pitts (1943) and Adaline (Widrow &
Hoff, 1960) establish linear threshold units. Minsky & Papert (1969) prove the limits of
single-layer networks. Hopfield (1982) and the Boltzmann machine (Hinton & Sejnowski,
1983) introduce energy-based learning. Backprop (1986) unlocks multi-layer networks.
The more recent papers (2016–2024) revisit Hebbian and contrastive learning as
biologically plausible alternatives or complements to backprop, and the modern Hopfield
network (2024) extends associative memory to continuous, high-capacity settings.

## Related areas

- **neuromorphic/** — shares the biological plausibility question; spiking neural networks
  are an alternative computational substrate to rate-coded backprop networks
- **interpretability/** — all interpretability work here assumes transformers trained with
  backprop; this directory is the prerequisite
- **agents/** — world models (Dreamer, TDMPC) are deep neural networks; this is the
  substrate they build on
- **meta-learning/** — gradient-based meta-learning (MAML) is backprop applied at two levels
