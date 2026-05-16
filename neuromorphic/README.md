# neuromorphic/

Can we build hardware that computes the way brains do? This directory covers neuromorphic
engineering — the design of chips and circuits that implement neural computation in analog
VLSI or digital spiking hardware, rather than in software running on conventional CPUs.
Papers span 1990 to 2021, from Carver Mead's founding work to modern Intel Loihi systems.

## Where to start

- **Mead (1990)** — the founding paper of neuromorphic engineering: analog VLSI circuits
  that implement neural computations in the physics of transistors, not in software
- **Mahowald & Douglas (1991) / Maass (1997)** — spiking neural networks as the third
  generation of neural network models; spikes as the native currency of biological
  computation
- **Davies et al., Loihi (2018)** — Intel's neuromorphic research chip; the current
  state of the art for on-chip learning with spiking networks

## How the papers relate

The arc moves from analog substrate to digital chips to applications. Mead (1990)
establishes the foundational principle: use transistor physics, not digital arithmetic.
Spiking neuron models (1991–1997) define the computational abstraction. TrueNorth (IBM,
2014) and Loihi (Intel, 2018) are large-scale digital implementations. The more recent
papers (2020–2021) cover memristors as synaptic devices, deep spiking networks, and
specific applications (gesture recognition, emulation tooling for Loihi).

## Related areas

- **neural-networks/** — neuromorphic systems implement neural computation; the rate-
  coded models in neural-networks/ are the software baseline that spiking networks
  aim to match or replace
- **complex-systems/** — self-organization and emergent computation are motivating ideas
  for both neuromorphic design and artificial life
