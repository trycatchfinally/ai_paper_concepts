# computation/

What can computation do, and what are its limits? This directory covers the mathematical
and philosophical foundations of computation — from the first published algorithm (Lovelace,
1843) through Turing's formalization of computability, Shannon's information theory,
dataflow and parallel computing architectures, and automated theorem proving up to 2023.
It spans 180 years and is the intellectual bedrock for every other area in this repo.

## Where to start

- **Lovelace (1843)** — the first algorithm and the idea of a general-purpose programmable
  machine, before any such machine existed
- **Turing (1936)** — what it means for a function to be computable; the universal machine
  and the halting problem; the origin of the stored-program computer
- **Shannon (1948)** — information as a measurable quantity; entropy and channel capacity;
  the theoretical basis for all digital communication

## How the papers relate

The main arc runs from the concept of a programmable machine (Lovelace) through the
formal definition of computation (Turing) and its information-theoretic dimension
(Shannon) to automated reasoning (Robinson 1965, mechanized reasoning 2016) and the
limits of computation (Gödel incompleteness and its implications for computing, surveyed
2023). Behavior and teleology (Wiener & Rosenblueth 1943) and Licklider's human-computer
symbiosis (1960) ask what computation is *for*, sitting alongside the mathematical
results about what it *can* do.

A parallel thread covers **dataflow and parallel computing**: Dennis & Misunas (1975)
proposed an architecture in which instructions fire as soon as their operands arrive,
replacing the sequential program counter with data-driven scheduling; Hillis & Steele
(1986) showed how this scales to massively parallel SIMD machines (the Connection
Machine), developing parallel prefix and scan algorithms that underpin modern GPU
computing.

## Related areas

- **symbolic-ai/** — classical AI systems are built on the logic and search foundations
  established here (resolution, unification, formal reasoning)
- **neural-networks/** — McCulloch & Pitts (1943) bridges computation and biology; their
  neuron model is framed as a logical, not biological, device
- **complex-systems/** — Wolfram's universality (1984) connects cellular automata to
  computability theory
