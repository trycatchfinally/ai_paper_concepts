# language/

How do machines process, generate, and understand language? This directory spans from
information-theoretic and linguistic foundations (Weaver 1949, Chomsky 1956) through
the long gap of rule-based NLP to the transformer era (2018+) and its scaling regime
(2020–2022). With 34 files it is the largest area in the repo.

## Where to start

- **Chomsky (1956)** — formal grammars and the Chomsky hierarchy; the mathematical
  framework that defined computational linguistics for decades
- **Weaver (1949)** — machine translation as cryptographic decoding; the memo that
  launched the field of MT and framed language as an information-theoretic problem
- **Devlin et al., BERT (2018)** — the pretraining paradigm: masked language modeling
  on large corpora followed by fine-tuning; the template for GPT, T5, and everything after

## How the papers relate

The papers fall into four clusters separated by a long gap in the middle.

The **early era** (1949–1970) covers information-theoretic MT (Weaver), formal grammars
and the Chomsky-Skinner debate, Bar-Hillel's limits of fully automatic MT, and ATN
parsers (Woods). Neural sequence models then redefined the field starting in 2017–2018
with transformers, BERT, and T5.

The **scaling regime** (2020–2022) covers scaling laws (Kaplan), GPT-3 few-shot
learning, emergent abilities, PaLM, Chinchilla, and chain-of-thought prompting.
Knowledge-grounded language (ATOMIC, COMET, CSKM) and retrieval augmentation (RAG) sit
alongside the pure scaling work.

The **transformer efficiency and analysis** cluster (2019–2021) asks what transformers
learn and how to make them cheaper: head pruning (Michel et al.) and BERT attention
probing (Clark et al.) study what attention heads actually do; LayerDrop (Fan et al.)
introduces structured depth dropout; Longformer, BigBird, Performers, and Sparse Scaling
Transformers each replace O(n²) attention with a more efficient pattern for long
sequences.

The **parameter-efficient adaptation** cluster covers prompting-era techniques: PET
(Schick & Schütze 2020) shows cloze-style patterns let small models match GPT-3 in
few-shot settings; soft prompt tuning (Lester et al. 2021) learns continuous prompt
embeddings rather than fine-tuning weights.

## Related areas

- **symbolic-ai/** — early NLP (ATN parsers, semantic grammars) emerged from knowledge
  representation; the Chomsky-Skinner debate is also relevant to symbolic AI's claims
- **meta-learning/** — in-context learning (ICL) is a form of meta-learning; the ICL
  papers in meta-learning/ are the theoretical counterpart to GPT-3's empirical results
- **agents/** — LLM-based reasoning agents (ReAct, Tree-of-Thoughts, Toolformer) build
  directly on the large language models covered here
- **interpretability/** — the models being interpreted in interpretability/ are
  transformers trained on language; language/ is the prerequisite
