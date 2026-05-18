# alignment/

Can we build AI systems that remain safe, honest, and aligned with human intent as they
scale? This directory covers AI safety, evaluation, and control — from early adversarial
robustness work (2013) through reward modeling and RLHF, goal misgeneralization, and
constitutional AI, to benchmark suites used to evaluate alignment-relevant capabilities
(MMLU, BigBench, ARC-AGI). It is the newest and fastest-moving area in the repo.

## Where to start

- **Amodei et al., Concrete Problems in AI Safety (2016)** — the foundational taxonomy:
  reward hacking, side effects, safe exploration, distributional shift, and scalable
  oversight; the problem statement that organized a decade of subsequent work
- **Christiano et al., RLHF (2018)** — learning a reward model from human preferences
  and optimizing against it; the technique that underlies ChatGPT, Claude, and most
  production AI assistants
- **Chollet, Measure of Intelligence (2019)** — the ARC benchmark and a formal definition
  of intelligence as skill-acquisition efficiency; reframes alignment evaluation around
  generalization rather than task performance

## How the papers relate

Three threads run through this directory, with Goodhart's law / specification gaming and
levels of AGI serving as theoretical anchors across all of them.

The **robustness thread** starts with adversarial examples (Szegedy 2013, Goodfellow
2015) — models failing in systematic, exploitable ways — and extends to goal
misgeneralization (2021) and reward hacking (2026), which generalize the problem from
input perturbations to deployment distributional shift. HANS (McCoy et al. 2019) belongs
here too: NLI models that exploit syntactic shortcuts are failing for the right answer
but the wrong reasons.

The **alignment techniques thread** covers the main interventions: RLHF (Christiano
2018), learning from feedback (Stiennon 2020), avoiding side effects via AUP (Turner
2020), and constitutional AI (Bai 2022). Ngo, Chan & Mindermann (ICLR 2024) provide the
theoretical account of why pretraining + RLHF may produce misaligned inner goals even
when surface behavior looks correct.

The **evaluation thread** asks how to measure alignment-relevant capability: MMLU (2020)
and BigBench (2022) benchmark broad knowledge and reasoning; ARC/ARC-AGI (Chollet 2019,
2025, 2026) benchmark abstract reasoning; debate (Irving 2018) and cooperative AI (Dafoe
2020) propose frameworks for multi-agent alignment. Specification gaming (2018, extended
by Bondarenko et al. 2025 to reasoning models) recurs across all three threads as the
canonical failure mode.

## Related areas

- **interpretability/** — mechanistic interpretability for safety (2024) bridges both
  areas; understanding model internals is a prerequisite for verifying alignment
- **agents/** — RLHF connects directly to agent training; PPO is the standard optimizer
  for RLHF fine-tuning
- **language/** — most alignment work targets language models; MMLU and BigBench are
  language benchmarks; constitutional AI uses LLM self-critique
