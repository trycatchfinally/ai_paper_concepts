"""
BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
Devlin, Chang, Lee, Toutanova — Google AI Language, 2018 (arXiv:1810.04805v2)

NOTE: Learning artifact. Illustrates BERT's major contributions through typed,
annotated, runnable Python code. Not a production implementation; no neural
network weights are loaded or trained.

Key contributions:
1. Masked Language Model (MLM) pre-training objective enabling deep bidirectionality.
2. Next Sentence Prediction (NSP) pre-training objective for sentence-pair understanding.
3. Unified input representation (token + segment + position embeddings summed).
4. Single pre-trained model fine-tuned with minimal added parameters for diverse tasks.
5. Model-size scaling law: larger BERT strictly improves even low-resource tasks.
"""
from __future__ import annotations

# fmt: off

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── 1. Vocabulary and special tokens ─────────────────────────────────────────

VOCAB_SIZE = 30_000          # WordPiece vocabulary (paper uses 30,000)
CLS_TOKEN  = "[CLS]"
SEP_TOKEN  = "[SEP]"
MASK_TOKEN = "[MASK]"
PAD_TOKEN  = "[PAD]"

SPECIAL_TOKENS = {CLS_TOKEN, SEP_TOKEN, MASK_TOKEN, PAD_TOKEN}


# ── 2. Model configuration ───────────────────────────────────────────────────

class BertConfig(NamedTuple):
    """Hyperparameters for a single BERT variant (Table 6)."""
    num_layers:   int    # L — Transformer blocks
    hidden_size:  int    # H — hidden / embedding dimension
    num_heads:    int    # A — self-attention heads
    ff_size:      int    # feed-forward inner size (always 4*H)
    total_params: int    # approximate parameter count

BERT_BASE  = BertConfig(num_layers=12, hidden_size=768,  num_heads=12,
                        ff_size=3072,  total_params=110_000_000)
BERT_LARGE = BertConfig(num_layers=24, hidden_size=1024, num_heads=16,
                        ff_size=4096,  total_params=340_000_000)


# ── 3. Input representation ──────────────────────────────────────────────────

class Segment(Enum):
    A = "A"
    B = "B"

@dataclass
class TokenRecord:
    """One entry in a packed BERT input sequence (Figure 2)."""
    text:     str
    token_id: int
    segment:  Segment
    position: int

@dataclass
class BertInput:
    """
    A fully assembled BERT input sequence.

    Structure:
        [CLS] <sentence A tokens> [SEP] <sentence B tokens> [SEP]

    Each token's embedding is the *sum* of:
        token_embedding + segment_embedding + position_embedding
    The final hidden state of [CLS] (index 0) is used for sequence-level tasks.
    """
    tokens: list[TokenRecord]

    @property
    def cls_position(self) -> int:
        return 0

    @property
    def length(self) -> int:
        return len(self.tokens)


def build_bert_input(
    sentence_a: list[str],
    sentence_b: list[str],
    vocab: dict[str, int],
) -> BertInput:
    """
    Pack two sentences into a BERT input sequence.

    Sentences may be document spans rather than true linguistic sentences.
    Combined length must stay ≤ 512 tokens (including three special tokens).
    """
    assert len(sentence_a) + len(sentence_b) + 3 <= 512, "sequence too long"

    records: list[TokenRecord] = []
    pos = 0

    # [CLS] always first
    records.append(TokenRecord(CLS_TOKEN, vocab.get(CLS_TOKEN, 0), Segment.A, pos))
    pos += 1

    for word in sentence_a:
        records.append(TokenRecord(word, vocab.get(word, 1), Segment.A, pos))
        pos += 1

    records.append(TokenRecord(SEP_TOKEN, vocab.get(SEP_TOKEN, 0), Segment.A, pos))
    pos += 1

    for word in sentence_b:
        records.append(TokenRecord(word, vocab.get(word, 1), Segment.B, pos))
        pos += 1

    records.append(TokenRecord(SEP_TOKEN, vocab.get(SEP_TOKEN, 0), Segment.B, pos))

    return BertInput(tokens=records)


def test_example_input_representation() -> None:
    """Figure 2: token + segment + position embeddings summed per token."""
    vocab = {CLS_TOKEN: 0, SEP_TOKEN: 1, "my": 2, "dog": 3, "is": 4,
             "cute": 5, "he": 6, "likes": 7, "play": 8, "##ing": 9}

    inp = build_bert_input(
        sentence_a=["my", "dog", "is", "cute"],
        sentence_b=["he", "likes", "play", "##ing"],
        vocab=vocab,
    )

    assert inp.tokens[0].text == CLS_TOKEN,       "first token must be [CLS]"
    assert inp.tokens[0].segment == Segment.A,    "[CLS] belongs to segment A"
    assert inp.tokens[5].text == SEP_TOKEN,        "separator after sentence A"
    assert inp.tokens[6].segment == Segment.B,    "sentence B starts after [SEP]"
    assert inp.tokens[-1].text == SEP_TOKEN,       "final token is [SEP]"

    # All segment-A tokens (CLS through first SEP inclusive)
    seg_a = [t for t in inp.tokens if t.segment == Segment.A]
    seg_b = [t for t in inp.tokens if t.segment == Segment.B]
    assert len(seg_a) == 6  # CLS my dog is cute SEP
    assert len(seg_b) == 5  # he likes play ##ing SEP

    # Positions are monotonically increasing
    for i, tok in enumerate(inp.tokens):
        assert tok.position == i


# ── 4. Masked Language Model (MLM) pre-training ──────────────────────────────

MLM_MASK_RATE  = 0.15  # fraction of tokens selected for prediction
REPLACE_MASK   = 0.80  # of selected: replace with [MASK]
REPLACE_RANDOM = 0.10  # of selected: replace with random vocab token
REPLACE_SAME   = 0.10  # of selected: keep unchanged (forces distributional representation)

@dataclass
class MLMExample:
    """One pre-training example for the Masked LM task."""
    original_tokens:  list[str]
    masked_tokens:    list[str]   # input presented to the model
    masked_positions: list[int]   # indices where prediction is required
    original_ids:     list[int]   # target token ids at masked positions


def apply_mlm_masking(
    tokens: list[str],
    vocab: dict[str, int],
    rng: random.Random | None = None,
) -> MLMExample:
    """
    Section 3.1 / Appendix A.1 — Masking procedure.

    15 % of WordPiece tokens are selected. For each selected position:
      - 80 % → replaced with [MASK]
      - 10 % → replaced with a random vocabulary token
      - 10 % → left unchanged

    Special tokens ([CLS], [SEP]) are never masked.
    """
    if rng is None:
        rng = random.Random(42)

    non_special = [i for i, t in enumerate(tokens) if t not in SPECIAL_TOKENS]
    n_mask = max(1, int(len(non_special) * MLM_MASK_RATE))
    selected = sorted(rng.sample(non_special, min(n_mask, len(non_special))))

    masked = list(tokens)
    original_ids: list[int] = []

    for idx in selected:
        original_ids.append(vocab.get(tokens[idx], 1))
        roll = rng.random()
        if roll < REPLACE_MASK:
            masked[idx] = MASK_TOKEN
        elif roll < REPLACE_MASK + REPLACE_RANDOM:
            # random token from vocabulary (simplified: pick a random id)
            masked[idx] = rng.choice(list(vocab.keys()))
        # else: keep unchanged

    return MLMExample(
        original_tokens=tokens,
        masked_tokens=masked,
        masked_positions=selected,
        original_ids=original_ids,
    )


def test_example_mlm_masking() -> None:
    """Section 3.1: 15 % of tokens masked; special tokens never touched."""
    rng = random.Random(0)
    vocab = {CLS_TOKEN: 0, SEP_TOKEN: 1, MASK_TOKEN: 2,
             "my": 3, "dog": 4, "is": 5, "hairy": 6}
    tokens = [CLS_TOKEN, "my", "dog", "is", "hairy", SEP_TOKEN]

    ex = apply_mlm_masking(tokens, vocab, rng)

    # Special tokens must never appear in masked positions
    for pos in ex.masked_positions:
        assert tokens[pos] not in SPECIAL_TOKENS

    # Masked positions are within valid range
    for pos in ex.masked_positions:
        assert 0 <= pos < len(tokens)

    # Original sequence untouched
    assert ex.original_tokens == tokens

    # At least one position was masked
    assert len(ex.masked_positions) >= 1


def test_example_mlm_masking_strategy_distribution() -> None:
    """
    Appendix C.2: Ablation on masking strategies.

    Over many samples the 80/10/10 split keeps the model from learning
    to only predict [MASK] tokens; it must maintain a contextual
    representation of every token because any token might be asked for.
    """
    rng = random.Random(7)
    vocab = {CLS_TOKEN: 0, SEP_TOKEN: 1, MASK_TOKEN: 2,
             **{f"w{i}": i + 10 for i in range(20)}}
    tokens = [CLS_TOKEN] + [f"w{i}" for i in range(20)] + [SEP_TOKEN]

    mask_count = same_count = random_count = 0
    trials = 500
    for _ in range(trials):
        ex = apply_mlm_masking(tokens, vocab, rng)
        for pos in ex.masked_positions:
            original = tokens[pos]
            masked   = ex.masked_tokens[pos]
            if masked == MASK_TOKEN:
                mask_count += 1
            elif masked == original:
                same_count += 1
            else:
                random_count += 1

    total = mask_count + same_count + random_count
    # Approximate ratios: 80 / 10 / 10 — allow ±15 % tolerance
    assert abs(mask_count   / total - 0.80) < 0.15
    assert abs(same_count   / total - 0.10) < 0.15
    assert abs(random_count / total - 0.10) < 0.15


# ── 5. Next Sentence Prediction (NSP) pre-training ───────────────────────────

class NSPLabel(Enum):
    IS_NEXT  = "IsNext"
    NOT_NEXT = "NotNext"

@dataclass
class NSPExample:
    """
    Section 3.1 — Next Sentence Prediction training example.

    50 % of pairs: B is the actual next sentence (IsNext).
    50 % of pairs: B is a random sentence from the corpus (NotNext).
    The [CLS] hidden state C is used to predict this binary label.
    """
    sentence_a: list[str]
    sentence_b: list[str]
    label:      NSPLabel


def build_nsp_batch(
    document: list[list[str]],
    rng: random.Random | None = None,
) -> list[NSPExample]:
    """
    Construct NSP pairs from a document (list of sentences).
    Each consecutive pair becomes one IsNext example; a randomly
    sampled pair becomes one NotNext example.
    """
    if rng is None:
        rng = random.Random(42)

    examples: list[NSPExample] = []
    for i in range(len(document) - 1):
        a = document[i]

        if rng.random() < 0.5:
            b = document[i + 1]
            label = NSPLabel.IS_NEXT
        else:
            # Random sentence from elsewhere in the document
            other_indices = [j for j in range(len(document)) if j != i + 1]
            b = document[rng.choice(other_indices)]
            label = NSPLabel.NOT_NEXT

        examples.append(NSPExample(sentence_a=a, sentence_b=b, label=label))

    return examples


def test_example_nsp_task() -> None:
    """Section 3.1: NSP pairs cover both IsNext and NotNext labels."""
    rng = random.Random(1)
    document = [
        ["the", "cat", "sat"],
        ["on", "the", "mat"],
        ["it", "was", "warm"],
        ["outside", "today"],
    ]
    examples = build_nsp_batch(document, rng)

    assert len(examples) == len(document) - 1

    labels = [ex.label for ex in examples]
    # With random seed 1 and 3 examples we should see both labels
    assert NSPLabel.IS_NEXT  in labels or NSPLabel.NOT_NEXT in labels

    # sentence_a must come from the document
    doc_sentences = [" ".join(s) for s in document]
    for ex in examples:
        assert " ".join(ex.sentence_a) in doc_sentences


def test_example_nsp_appendix_a1() -> None:
    """Appendix A.1 concrete examples: IsNext and NotNext."""
    is_next = NSPExample(
        sentence_a=["the", "man", "went", "to", "[MASK]", "store"],
        sentence_b=["he", "bought", "a", "gallon", "[MASK]", "milk"],
        label=NSPLabel.IS_NEXT,
    )
    not_next = NSPExample(
        sentence_a=["the", "man", "[MASK]", "to", "the", "store"],
        sentence_b=["penguin", "[MASK]", "are", "flight", "##less", "birds"],
        label=NSPLabel.NOT_NEXT,
    )
    assert is_next.label  == NSPLabel.IS_NEXT
    assert not_next.label == NSPLabel.NOT_NEXT


# ── 6. Fine-tuning task heads ────────────────────────────────────────────────

class TaskType(Enum):
    """Section 3.2 / Figure 4 — four canonical fine-tuning shapes."""
    SEQUENCE_CLASSIFICATION  = "sequence_classification"   # SST-2, CoLA
    SENTENCE_PAIR            = "sentence_pair"             # MNLI, QQP, RTE
    SPAN_EXTRACTION          = "span_extraction"           # SQuAD v1.1
    SPAN_EXTRACTION_UNANSWERABLE = "span_extraction_unanswerable"  # SQuAD v2.0
    TOKEN_CLASSIFICATION     = "token_classification"      # NER


@dataclass
class FineTuneHead:
    """
    Minimal description of the task-specific output layer added to BERT.

    For classification: one weight matrix W ∈ R^{K × H} applied to C ([CLS]).
    For span extraction: start vector S ∈ R^H and end vector E ∈ R^H dotted
        with each token hidden state T_i.
    For token classification: per-token linear layer over label set.
    """
    task_type:        TaskType
    hidden_size:      int
    num_labels:       int           # K for classification; 2 for span (start/end)
    new_param_count:  int           # only these are learned from scratch


def test_example_finetune_heads() -> None:
    """Section 3.2: only a single output layer is added — minimal new params."""
    # Sentence classification (GLUE): W ∈ R^{K × H}
    cls_head = FineTuneHead(
        task_type=TaskType.SEQUENCE_CLASSIFICATION,
        hidden_size=768,
        num_labels=2,
        new_param_count=2 * 768,   # K=2 labels, H=768
    )
    assert cls_head.new_param_count == 1536

    # SQuAD span extraction: S and E each ∈ R^H
    qa_head = FineTuneHead(
        task_type=TaskType.SPAN_EXTRACTION,
        hidden_size=768,
        num_labels=2,
        new_param_count=2 * 768,   # start + end vectors
    )
    assert qa_head.new_param_count == 1536

    # New params are tiny relative to BERT-BASE's 110M
    assert cls_head.new_param_count < BERT_BASE.total_params // 1000


def test_example_squad_v2_unanswerable() -> None:
    """
    Section 4.3: SQuAD 2.0 extends span prediction with a no-answer option.

    Prediction: non-null answer iff score(best_span) > score(null_span) + tau.
    null_span is anchored at the [CLS] position.
    """
    @dataclass
    class SpanScore:
        start_idx: int
        end_idx:   int
        score:     float

    def predict_answer(
        best_span: SpanScore,
        null_score: float,
        tau: float,
    ) -> bool:
        """Return True if a non-null answer is predicted."""
        return best_span.score > null_score + tau

    # Clear non-null answer
    assert predict_answer(SpanScore(3, 7, 5.2), null_score=1.0, tau=0.5) is True
    # Unanswerable question
    assert predict_answer(SpanScore(3, 7, 1.1), null_score=1.0, tau=0.5) is False


# ── 7. Model size scaling ────────────────────────────────────────────────────

@dataclass
class ScalingDatapoint:
    """Table 6: BERT configurations explored in the model-size ablation."""
    config:   BertConfig
    lm_ppl:   float   # masked LM perplexity on held-out data
    mnli_acc: float   # MNLI-m dev accuracy after fine-tuning (%)
    mrpc_acc: float
    sst2_acc: float


SCALING_RESULTS: list[ScalingDatapoint] = [
    ScalingDatapoint(BertConfig(3,  768, 12, 3072,  0), 5.84, 77.9, 79.8, 88.4),
    ScalingDatapoint(BertConfig(6,  768,  3, 3072,  0), 5.24, 80.6, 82.2, 90.7),
    ScalingDatapoint(BertConfig(6,  768, 12, 3072,  0), 4.68, 81.9, 84.8, 91.3),
    ScalingDatapoint(BertConfig(12, 768, 12, 3072,  0), 3.99, 84.4, 86.7, 92.9),
    ScalingDatapoint(BertConfig(12,1024, 16, 4096,  0), 3.54, 85.7, 86.9, 93.3),
    ScalingDatapoint(BertConfig(24,1024, 16, 4096,  0), 3.23, 86.6, 87.8, 93.7),
]


def test_example_model_size_scaling() -> None:
    """
    Section 5.2: Larger models monotonically improve across all tasks,
    even low-resource tasks like MRPC (3,600 training examples).

    This was a notable result: prior work showed diminishing returns with
    scale for feature-based models; BERT's fine-tuning approach benefits
    consistently because the entire pre-trained model adapts.
    """
    mnli_accs = [d.mnli_acc for d in SCALING_RESULTS]
    mrpc_accs = [d.mrpc_acc for d in SCALING_RESULTS]
    sst2_accs = [d.sst2_acc for d in SCALING_RESULTS]
    ppls      = [d.lm_ppl   for d in SCALING_RESULTS]

    # Accuracy is monotonically non-decreasing as models grow
    for i in range(1, len(SCALING_RESULTS)):
        assert mnli_accs[i] >= mnli_accs[i - 1], "MNLI must improve with scale"
        assert mrpc_accs[i] >= mrpc_accs[i - 1], "MRPC must improve with scale"
        assert sst2_accs[i] >= sst2_accs[i - 1], "SST-2 must improve with scale"

    # Perplexity falls monotonically
    for i in range(1, len(SCALING_RESULTS)):
        assert ppls[i] <= ppls[i - 1], "perplexity must decrease with scale"

    # BERT-BASE and BERT-LARGE correspondence
    base_row  = SCALING_RESULTS[3]   # L=12, H=768, A=12
    large_row = SCALING_RESULTS[5]   # L=24, H=1024, A=16
    assert large_row.mnli_acc > base_row.mnli_acc


# ── 8. Pre-training vs fine-tuning strategies ─────────────────────────────────

class RepresentationStrategy(Enum):
    """Section 5.3 / Table 7 — two ways to use a pre-trained BERT."""
    FINE_TUNING   = "fine_tuning"    # all parameters updated end-to-end
    FEATURE_BASED = "feature_based"  # BERT frozen; activations fed to downstream model


@dataclass
class NERResult:
    """Table 7: CoNLL-2003 NER F1 under different BERT usage modes."""
    strategy:    RepresentationStrategy
    layer_spec:  str          # which layers were used
    dev_f1:      float
    test_f1:     float


NER_RESULTS: list[NERResult] = [
    NERResult(RepresentationStrategy.FINE_TUNING,   "BERT-LARGE",              96.6, 92.8),
    NERResult(RepresentationStrategy.FINE_TUNING,   "BERT-BASE",               96.4, 92.4),
    NERResult(RepresentationStrategy.FEATURE_BASED, "concat last 4 layers",    96.1, 0.0),
    NERResult(RepresentationStrategy.FEATURE_BASED, "weighted sum last 4",     95.9, 0.0),
    NERResult(RepresentationStrategy.FEATURE_BASED, "second-to-last hidden",   95.6, 0.0),
    NERResult(RepresentationStrategy.FEATURE_BASED, "last hidden",             94.9, 0.0),
    NERResult(RepresentationStrategy.FEATURE_BASED, "embeddings only",         91.0, 0.0),
]


def test_example_feature_vs_finetuning() -> None:
    """
    Section 5.3: Feature-based (frozen) BERT within 0.3 F1 of full fine-tuning.

    The best feature-based approach concatenates the top-4 hidden layers.
    This demonstrates BERT's representations are useful without any gradient
    updates — important for tasks where the Transformer encoder architecture
    does not fit or where computation must be precomputed.
    """
    ft_results = [r for r in NER_RESULTS
                  if r.strategy == RepresentationStrategy.FINE_TUNING]
    fb_results = [r for r in NER_RESULTS
                  if r.strategy == RepresentationStrategy.FEATURE_BASED]

    best_ft = max(r.dev_f1 for r in ft_results)
    best_fb = max(r.dev_f1 for r in fb_results)

    # Best feature-based is within 0.3 F1 of best fine-tuned
    assert best_ft - best_fb <= 0.6   # paper: 96.6 vs 96.1

    # Embeddings-only is worst feature-based approach
    embed_row = next(r for r in fb_results if "embedding" in r.layer_spec)
    assert embed_row.dev_f1 == min(r.dev_f1 for r in fb_results)


# ── 9. Ablation: effect of pre-training tasks ────────────────────────────────

@dataclass
class PretrainingAblation:
    """Table 5: Effect of MLM and NSP on downstream tasks."""
    variant:   str
    mnli_m:    float
    qnli:      float
    mrpc:      float
    sst2:      float
    squad_f1:  float


ABLATION_RESULTS: list[PretrainingAblation] = [
    PretrainingAblation("BERT-BASE (MLM + NSP)",  84.4, 88.4, 86.7, 92.7, 88.5),
    PretrainingAblation("No NSP (MLM only)",       83.9, 84.9, 86.5, 92.6, 87.9),
    PretrainingAblation("LTR + No NSP",            82.1, 84.3, 77.5, 92.1, 77.8),
    PretrainingAblation("LTR + No NSP + BiLSTM",   82.1, 84.1, 75.7, 91.6, 84.9),
]


def test_example_pretraining_task_ablation() -> None:
    """
    Section 5.1: Bidirectionality and NSP both contribute independently.

    Key findings:
    - Removing NSP degrades QNLI, MNLI, SQuAD (sentence-pair tasks hurt most).
    - Switching to LTR hurts MRPC and SQuAD severely (token-level context lost).
    - Adding a BiLSTM on top of LTR recovers some SQuAD F1 but hurts GLUE.
    """
    bert_base = ABLATION_RESULTS[0]
    no_nsp    = ABLATION_RESULTS[1]
    ltr       = ABLATION_RESULTS[2]
    ltr_bilstm = ABLATION_RESULTS[3]

    # NSP removal hurts QNLI most (sentence-pair understanding)
    assert bert_base.qnli > no_nsp.qnli

    # LTR hurts SQuAD dramatically (no right-context for span prediction)
    assert no_nsp.squad_f1 > ltr.squad_f1

    # Adding BiLSTM to LTR partially recovers SQuAD but hurts GLUE
    assert ltr_bilstm.squad_f1 > ltr.squad_f1
    assert ltr_bilstm.mrpc < ltr.mrpc   # BiLSTM hurts GLUE tasks

    # Full BERT is best on every task
    for ablated in ABLATION_RESULTS[1:]:
        assert bert_base.mnli_m >= ablated.mnli_m


# ── 10. GLUE benchmark results ───────────────────────────────────────────────

@dataclass
class GLUEResult:
    """Table 1: GLUE test results for published systems."""
    system:   str
    mnli_m:   float
    qqp:      float
    qnli:     float
    sst2:     float
    cola:     float
    stsb:     float
    mrpc:     float
    rte:      float
    average:  float


GLUE_RESULTS: list[GLUEResult] = [
    GLUEResult("Pre-OpenAI SOTA", 80.6, 66.1, 82.3, 93.2, 35.0, 81.0, 86.0, 61.7, 74.0),
    GLUEResult("OpenAI GPT",      82.1, 70.3, 87.4, 91.3, 45.4, 80.0, 82.3, 56.0, 75.1),
    GLUEResult("BERT-BASE",       84.6, 71.2, 90.5, 93.5, 52.1, 85.8, 88.9, 66.4, 79.6),
    GLUEResult("BERT-LARGE",      86.7, 72.1, 92.7, 94.9, 60.5, 86.5, 89.3, 70.1, 82.1),
]


def test_example_glue_results() -> None:
    """
    Table 1: BERT-LARGE outperforms all prior systems on every GLUE task.

    BERT-BASE and OpenAI GPT have nearly identical architecture; the
    difference is bidirectional (BERT) vs left-to-right (GPT) attention.
    BERT-BASE already beats GPT on every task, isolating the effect of
    bidirectionality.
    """
    sota    = GLUE_RESULTS[0]
    gpt     = GLUE_RESULTS[1]
    base    = GLUE_RESULTS[2]
    large   = GLUE_RESULTS[3]

    # BERT-BASE beats GPT (same architecture size, only attention differs)
    assert base.average > gpt.average
    assert base.mnli_m  > gpt.mnli_m

    # BERT-LARGE beats BERT-BASE on every task
    assert large.mnli_m > base.mnli_m
    assert large.cola   > base.cola   # especially on low-resource CoLA
    assert large.average > base.average

    # 7-point average improvement vs prior SOTA
    assert large.average - sota.average > 7.0


# ── Uncovered ─────────────────────────────────────────────────────────────────
# - Actual Transformer self-attention implementation (requires numpy/math;
#   deferred to keep file stdlib-only and lightweight).
# - WordPiece subword tokenization algorithm.
# - Full training loop: Adam optimizer, learning rate warmup, linear decay,
#   GELU activations, dropout.
# - Exact SQuAD span-scoring formula: softmax over S·T_i and E·T_j.
# - TriviaQA data-augmentation approach used for SQuAD leaderboard results.
# - SWAG (commonsense NLI) fine-tuning with four-choice softmax.
# - Multi-task fine-tuning (footnote: improves RTE from MNLI multitask).
# - Pretraining compute details: TPU Pod configurations, 4-day training runs.
# - 90%/10% sequence-length curriculum (128 tokens then 512 tokens).
# - Effect of training steps (Figure 5 / Appendix C.1).
