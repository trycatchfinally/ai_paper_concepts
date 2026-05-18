# symbolic-ai/

Can intelligence be achieved by manipulating symbols according to explicit rules? This
directory covers the classical AI tradition — from early visions of machine reasoning
(1945–1966) through the knowledge representation era (1969–1986) to non-monotonic logic
and heuristic search (1980–2011). It is the longest-running research program in AI,
predating neural approaches and still relevant to formal reasoning systems.

## Where to start

- **Newell & Simon, GPS (1961)** — means-ends analysis as a general problem-solving
  architecture; the cognitive model that grounded decades of subsequent work
- **Minsky, Frames (1974)** — knowledge representation via stereotyped structures with
  defaults and slots; directly ancestral to object-oriented programming and ontologies
- **Newell & Simon, Physical Symbol Systems (1980)** — the theoretical claim that symbol
  manipulation is necessary and sufficient for general intelligence; the central thesis
  of classical AI

## How the papers relate

The papers fall into three historical waves.

The **first wave** (1945–1966) covers early visions and prototype systems: Bush's Memex,
Shannon's chess program, McCarthy's Advice Taker, GPS, and ELIZA.

The **second wave** (1969–1986) is the knowledge representation era. The semantic
network sub-arc is especially dense: Quillian's TLC (1969) is the first large-scale
semantic memory model; Collins & Quillian (1969) ground it in psycholinguistics by
showing retrieval time scales with hierarchical distance; spreading activation (Quillian
1966, Collins & Loftus 1975) generalizes this to a continuous propagation model; and
Sowa (1992, two entries) provides the encyclopedic taxonomy of semantic network types.
Frames (Minsky 1974), situation calculus, scripts, and event calculus complete the wave.

The **third wave** (1980–2011) addresses the brittleness of classical systems via
non-monotonic logic (circumscription, default logic), description logics (KL-ONE), and
efficient search (bidirectional heuristics, anytime A*). Levesque & Brachman (1987)
anchor it theoretically: full first-order expressiveness makes inference intractable, and
tractable subsets like KL-ONE's description logic trade expressiveness for decidability
— a tradeoff that still shapes knowledge representation design. The Chinese Room (Searle
1980) and the logicism critique appear as philosophical challenges to the whole program.

## Related areas

- **computation/** — classical AI inherits its formal foundations from logic and
  computability theory (Turing, resolution/unification)
- **language/** — early NLP (ATN parsers, semantic grammars) grew directly out of
  knowledge representation work
- **neural-networks/** — the rival paradigm; the contrast between symbolic and
  connectionist approaches is a recurring theme
