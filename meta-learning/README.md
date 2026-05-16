# meta-learning/

How can a system learn to learn — adapting to new tasks quickly from few examples? This
directory covers few-shot and meta-learning from 2017 to 2022. It is the smallest and
most cohesive directory: 8 files, a tight cluster of papers from a single concentrated
research period.

## Where to start

- **Finn et al., MAML (2017)** — model-agnostic meta-learning via gradient-based
  optimization: find an initialization that can be fine-tuned to any task in a few steps
- **Snell et al., Prototypical Networks (2017)** — metric-based few-shot learning:
  classify by distance to per-class prototype embeddings in a learned space

## How the papers relate

Two main approaches and then a third that superseded both. **Gradient-based** meta-
learning (MAML) treats the learning algorithm itself as learnable. **Metric-based**
methods (prototypical networks, meta-baseline) learn an embedding space where few-shot
classification reduces to nearest-neighbor. Both dominated 2017–2020. From 2021 onward
the field largely converged on **in-context learning** as a third approach: large
language models that adapt to new tasks purely through their context window, with no
weight updates. The ICL papers here (Xie et al. 2021, Min et al. 2022, Kirsch et al.
2022) provide the theoretical grounding for why this works.

## Related areas

- **language/** — in-context learning is demonstrated empirically by GPT-3 (language/);
  the papers here provide the theoretical account of why it works
- **agents/** — few-shot and in-context adaptation are used extensively in LLM-based
  agent architectures
- **neural-networks/** — gradient-based meta-learning (MAML) is backpropagation applied
  at two levels of optimization
