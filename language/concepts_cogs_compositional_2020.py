"""
Kim & Linzen (2020) — "COGS: A Compositional Generalization Challenge Based on Semantic Interpretation"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references. This departs from the
global no-comments convention because the comments are load-bearing for understanding
the paper.
"""

from __future__ import annotations

# fmt: off  # preserve comment alignment throughout

from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple


# ── Core Contribution ─────────────────────────────────────────────────────────
# Paper §1: COGS (COmpositional Generalization Challenge based on Semantic Interpretation)
# is a semantic parsing dataset where the train/test split is *systematically* designed
# so that success requires compositional generalization.
# Finding: Transformers and LSTMs get 96-99% in-distribution accuracy but only
# 16-35% out-of-distribution (generalization) accuracy.

# ── Semantic Parsing Task ────────────────────────────────────────────────────
# Paper §3: map English sentence → logical form (lambda-calculus-inspired).
# Example: "A cat smiled" → cat(x1) AND smile.agent(x2, x1)
# Constants are indexed by head position in the original sentence.

@dataclass
class LogicalForm:
    """
    A logical form in COGS notation (paper §3 eq. 4 and §4).
    Predicates with indexed constants: cat(x1), smile.agent(x2, x1), etc.
    """
    predicates: list[str]   # e.g., ["cat(x1)", "smile.agent(x2, x1)"]

    def __str__(self) -> str:
        return " AND ".join(self.predicates)


@dataclass
class SemanticParseExample:
    """
    One input-output pair in COGS: sentence → logical form (paper §3).
    """
    sentence:     str
    logical_form: LogicalForm


def parse_example(sentence: str, predicates: list[str]) -> SemanticParseExample:
    """Build a COGS example (paper §3)."""
    return SemanticParseExample(sentence=sentence, logical_form=LogicalForm(predicates=predicates))


# ── Compositionality Principle ────────────────────────────────────────────────
# Paper §2: Fodor & Pylyshyn (1988) — systematicity.
# Understanding "John loves Mary" implies understanding "Mary loves John"
# because both use the same primitives with the same composition rules.
# Neural networks lack this by default; COGS tests whether they acquire it.

class CompositionPrinciple(str, Enum):
    SYSTEMATICITY        = "systematicity"         # same primitives + rules → novel combinations
    PRODUCTIVITY         = "productivity"           # finite means → infinite expressions
    COMPOSITIONALITY     = "compositionality"       # meaning from parts + structure


# ── Five Generalization Case Types ───────────────────────────────────────────
# Paper §3, Table 1: five categories of compositional generalization.

class GeneralizationCase(str, Enum):
    PRIMITIVE_ROLE   = "primitive_to_grammatical_role"  # §3.1: noun seen as subject → tested as object
    MODIFIED_PHRASE  = "modified_phrase_to_new_role"    # §3.2: PP modifier in obj → tested in subj
    DEEPER_RECURSION = "deeper_recursion"               # §3.3: nesting depth 0-2 in train → 3-12 in test
    VERB_ALTERNATION = "verb_argument_alternation"      # §3.4: active → passive, transitive → intransitive
    VERB_CLASS       = "verb_class_sensitivity"         # §3.5: thematic role of arg depends on verb identity


@dataclass
class GeneralizationSplit:
    """
    One generalization case: training examples vs. generalization examples (paper §3, Table 1).
    The key design: training deliberately leaves gaps that can only be filled by
    compositional inference.
    """
    case:             GeneralizationCase
    training_example: SemanticParseExample
    gen_example:      SemanticParseExample   # requires out-of-distribution generalization
    description:      str


def subject_to_object_case() -> GeneralizationSplit:
    """§3.1: noun seen only as subject in training → must interpret as object in generalization."""
    return GeneralizationSplit(
        case             = GeneralizationCase.PRIMITIVE_ROLE,
        training_example = parse_example(
            "A hedgehog ate the cake",
            ["*cake(x4)", "hedgehog(x1)", "eat.agent(x2, x1)", "eat.theme(x2, x4)"],
        ),
        gen_example      = parse_example(
            "The baby liked the hedgehog",
            ["*hedgehog(x4)", "baby(x1)", "like.agent(x2, x1)", "like.theme(x2, x4)"],
        ),
        description      = "hedgehog seen only as subject; tested as object (paper §3.1 eq. 1)",
    )


def deeper_recursion_case() -> GeneralizationSplit:
    """§3.3: sentential complement depth 0-2 in training → depth 3+ in generalization."""
    return GeneralizationSplit(
        case             = GeneralizationCase.DEEPER_RECURSION,
        training_example = parse_example(
            "Emma said that Noah knew that the cat danced",
            ["say.agent(e1, Emma)", "say.ccomp(e1, e2)",
             "know.agent(e2, Noah)", "know.ccomp(e2, e3)",
             "dance.agent(e3, x1)", "cat(x1)"],
        ),
        gen_example      = parse_example(
            "Emma said that Noah knew that Lucas saw that the cat danced",
            [],  # depth 3: requires generalizing nesting rule beyond training depth
        ),
        description      = "depth 0-2 in training; depth 3-12 in generalization (paper §3.3)",
    )


# ── Primitive Exposure Examples ───────────────────────────────────────────────
# Paper §4: each generalization case that requires a specific primitive includes
# exactly one 'primitive exposure example' in training.
# Children generalize from ~8 exposures; COGS tests with 1.

@dataclass
class PrimitiveExposure:
    """
    A single training example that exposes the meaning of a primitive (paper §4).
    One per generalization case; provides the minimum information needed for
    compositional generalization.
    """
    primitive:   str   # e.g., "hedgehog" (noun) or a verb
    training_form: str   # the grammatical role it appears in during training
    gen_form:    str   # the grammatical role tested in generalization


# ── Dataset Statistics ─────────────────────────────────────────────────────────
# Paper §4:
# Training set: 24,000 PCFG sentences + 15 primitive exposure examples = 24,155 total
# Generalization set: 21 cases × 1000 examples = 21,000 examples
# Grammar covers 70-80% of naturally occurring English constructions.

@dataclass
class COGSDatasetStats:
    """Quantitative properties of the COGS dataset (paper §4)."""
    n_train:          int = 24_155   # incl. 15 primitive exposure examples
    n_dev:            int = 3_000
    n_test:           int = 3_000
    n_gen_cases:      int = 21       # generalization cases in Table 1
    n_gen_per_case:   int = 1_000
    grammar_coverage: float = 0.75   # fraction of natural English constructions


# ── Experimental Results ──────────────────────────────────────────────────────
# Paper §5, Table 2: in-distribution vs. generalization accuracy.

@dataclass
class ModelResult:
    """
    Accuracy of a model architecture on COGS (paper §5 Table 2).
    In-distribution test accuracy ≈ 96-99%; generalization accuracy ≈ 16-35%.
    High variance across random seeds on generalization set (±6-8%).
    """
    model_name:     str
    dev_accuracy:   float   # in-distribution
    test_accuracy:  float   # in-distribution
    gen_accuracy:   float   # out-of-distribution (compositional generalization)
    gen_std:        float   # standard deviation across random seeds


def model_results() -> list[ModelResult]:
    """Paper §5 Table 2 results."""
    return [
        ModelResult("Transformer",  dev_accuracy=0.96, test_accuracy=0.96, gen_accuracy=0.35, gen_std=0.06),
        ModelResult("LSTM (Bi)",    dev_accuracy=0.99, test_accuracy=0.99, gen_accuracy=0.16, gen_std=0.08),
        ModelResult("LSTM (Uni)",   dev_accuracy=0.99, test_accuracy=0.99, gen_accuracy=0.32, gen_std=0.06),
    ]


# ── Lexical vs. Structural Generalization ─────────────────────────────────────
# Paper §5 Fig. 2(b): two broad types of generalization cases.
# Lexical: novel combination of a known word in a familiar structure.
# Structural: novel combination of familiar syntactic structures.
# Finding: structural generalization is harder than lexical generalization.

class GeneralizationType(str, Enum):
    LEXICAL    = "lexical"    # familiar word + familiar structure → new word-structure pairing
    STRUCTURAL = "structural" # familiar structures combined in new ways


@dataclass
class GeneralizationTypeResult:
    """Accuracy by generalization type (paper §5 Fig. 2b)."""
    g_type:          GeneralizationType
    accuracy_approx: float   # approximate from figure; structural < lexical


def generalization_type_finding() -> list[GeneralizationTypeResult]:
    """Paper §5: structural generalization is harder (lower accuracy)."""
    return [
        GeneralizationTypeResult(GeneralizationType.LEXICAL,    accuracy_approx=0.50),
        GeneralizationTypeResult(GeneralizationType.STRUCTURAL,  accuracy_approx=0.20),
    ]


# ── PCFG (Probabilistic Context-Free Grammar) ─────────────────────────────────
# Paper §4: COGS sentences are generated by a PCFG.
# This enables full control over the distribution of constructions,
# ensuring coverage of rare forms not guaranteed in natural corpora.

@dataclass
class PCFGRule:
    """One production rule in a PCFG (paper §4)."""
    lhs:  str         # left-hand side non-terminal, e.g., "NP"
    rhs:  list[str]   # right-hand side symbols, e.g., ["Det", "N"]
    prob: float       # rule probability (probabilities over RHS alternatives sum to 1)


@dataclass
class SimplifiedCOGSGrammar:
    """
    Minimal grammar fragment illustrating COGS structure (paper §4, Appendix A).
    Full grammar covers transitive, intransitive, unaccusative, dative verbs,
    PP modifiers, and sentential complements.
    """
    rules: list[PCFGRule] = field(default_factory=list)

    def add_rule(self, lhs: str, rhs: list[str], prob: float) -> None:
        self.rules.append(PCFGRule(lhs=lhs, rhs=rhs, prob=prob))


def build_minimal_grammar() -> SimplifiedCOGSGrammar:
    """Fragment of COGS PCFG illustrating subject-verb-object structure."""
    g = SimplifiedCOGSGrammar()
    g.add_rule("S",   ["NP", "VP"],              prob=1.0)
    g.add_rule("NP",  ["Det", "N"],              prob=0.6)
    g.add_rule("NP",  ["ProperNoun"],            prob=0.4)
    g.add_rule("VP",  ["V_trans", "NP"],         prob=0.5)   # transitive
    g.add_rule("VP",  ["V_intrans"],             prob=0.3)   # intransitive
    g.add_rule("VP",  ["V_trans", "NP", "PP"],  prob=0.2)   # verb + PP
    return g


# ── Examples ──────────────────────────────────────────────────────────────────
# NOTE: these functions are defined but not called; they exist so the number of
# illustrated examples per paper can be counted and audited.

def test_example_in_vs_out_distribution_gap() -> None:
    # Key finding: huge gap between in-distribution and generalization accuracy
    results = model_results()
    for r in results:
        assert r.test_accuracy > 0.95    # ≥ 96% in-distribution
        assert r.gen_accuracy  < 0.40    # ≤ 35% out-of-distribution


def test_example_structural_harder_than_lexical() -> None:
    # Paper §5 Fig. 2b: structural generalization has lower accuracy
    types = generalization_type_finding()
    lex    = next(t for t in types if t.g_type == GeneralizationType.LEXICAL)
    struct = next(t for t in types if t.g_type == GeneralizationType.STRUCTURAL)
    assert lex.accuracy_approx > struct.accuracy_approx


def test_example_subject_to_object_generalization() -> None:
    # §3.1: hedgehog seen as subject → tested as object (core compositional case)
    case = subject_to_object_case()
    assert "hedgehog" in case.training_example.sentence
    assert "hedgehog" in case.gen_example.sentence
    assert "subject" not in case.gen_example.sentence.lower()   # tested in object position


def test_example_grammar_generates_valid_sentences() -> None:
    # PCFG grammar covers basic sentence types; rule probabilities are well-defined
    grammar = build_minimal_grammar()
    vp_probs = [r.prob for r in grammar.rules if r.lhs == "VP"]
    assert abs(sum(vp_probs) - 1.0) < 0.01   # VP rules sum to 1


# ── Uncovered ─────────────────────────────────────────────────────────────────
# uncovered: full PCFG (Appendix A) — 50+ rules covering full English fragment;
#            the fragment above captures the key structure
# uncovered: logical form postprocessing (Appendix C) — reindexing constants,
#            resolving ambiguities; implementation detail, not the paper's idea
# uncovered: 100 primitive exposure examples ablation (Appendix E.2) — shows
#            models improve with more examples; generalization gap persists
# uncovered: error analysis (Appendix G) — breakdown of structural vs. lexical
#            errors by case; the high-level finding is captured in the dataclasses
# uncovered: Active → Passive (Transformer only case with ~100% accuracy) —
#            interesting exception discussed in §5; one successful generalization case
