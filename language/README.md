# language/

How do machines process, generate, and understand language? This directory spans from
information-theoretic and linguistic foundations (Weaver 1949, Chomsky 1956) through
the long gap of rule-based NLP to the transformer era (2018+) and its scaling regime
(2020–2022). With 25 files it is the largest area in the repo.

## Where to start

- **Chomsky (1956)** — formal grammars and the Chomsky hierarchy; the mathematical
  framework that defined computational linguistics for decades
- **Weaver (1949)** — machine translation as cryptographic decoding; the memo that
  launched the field of MT and framed language as an information-theoretic problem
- **Devlin et al., BERT (2018)** — the pretraining paradigm: masked language modeling
  on large corpora followed by fine-tuning; the template for GPT, T5, and everything after

## How the papers relate

Two eras with a wide gap between them. The early era (1949–1970) covers information-
theoretic MT (Weaver), formal grammars and the Chomsky-Skinner debate, Bar-Hillel's
limits of fully automatic high-quality MT, and ATN parsers (Woods). There is then a
jump to 2017–2018 when neural sequence models (transformers, BERT, T5) redefined the
field. The 2020–2022 papers cover the scaling regime: scaling laws (Kaplan), GPT-3
few-shot learning, emergent abilities, PaLM, Chinchilla, and the chain-of-thought
prompting that enabled reasoning in large models. Knowledge-grounded language (ATOMIC,
COMET, CSKM) and retrieval augmentation (RAG) sit alongside the pure scaling work.

## Related areas

- **symbolic-ai/** — early NLP (ATN parsers, semantic grammars) emerged from knowledge
  representation; the Chomsky-Skinner debate is also relevant to symbolic AI's claims
- **meta-learning/** — in-context learning (ICL) is a form of meta-learning; the ICL
  papers in meta-learning/ are the theoretical counterpart to GPT-3's empirical results
- **agents/** — LLM-based reasoning agents (ReAct, Tree-of-Thoughts, Toolformer) build
  directly on the large language models covered here
- **interpretability/** — the models being interpreted in interpretability/ are
  transformers trained on language; language/ is the prerequisite
