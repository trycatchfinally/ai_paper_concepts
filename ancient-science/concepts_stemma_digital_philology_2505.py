"""
Kapitan (2025) — "A digital perspective on the role of a stemma in material-philological transmission studies"

NOTE: This file is a learning artifact, not a runnable tool. Inline comments connect
Python identifiers to paper terminology and section references.
"""

from __future__ import annotations

# fmt: off

from dataclasses import dataclass, field
from typing import ClassVar
from collections import defaultdict

# --- Core data structures ---

@dataclass
class Manuscript:
    """A single witness (manuscript or printed edition) in the tradition."""
    siglum: str          # short identifier used in the apparatus (e.g. "A601", "P67")
    repository: str
    date_written: int    # approximate year
    is_print_edition: bool = False

@dataclass
class Reading:
    """
    A single textual reading for one variant site (one <app> element in TEI-XML).
    Multiple witnesses may share the same reading_id, indicating they agree at this site.
    """
    site_id: int          # corresponds to <app> element index
    reading_id: int       # numeric value assigned to this reading (paper §3.1 step 2)
    witnesses: list[str]  # siglum values sharing this reading (values of @wit attribute)

@dataclass
class Apparatus:
    """
    The full variant apparatus for a tradition — a list of variant sites.
    Each site has one lemma reading (base text) and ≥1 variant readings.
    Corresponds to all <app> elements in the TEI-XML encoding (§3.1 step 1).
    """
    sites: list[list[Reading]] = field(default_factory=list)  # sites[i] = readings at site i


def tei_xml_to_pars_matrix(apparatus: Apparatus, all_sigla: list[str]) -> list[list[int]]:
    """
    Step 2 of the workflow (§3.1): convert TEI-XML variant apparatus to the
    numeric matrix required by PARS (PHYLIP Parsimony program).

    Returns matrix[witness_index][site_index] = reading_id.
    PARS treats identical numeric values as shared readings (synapomorphies).
    """
    # initialize: -1 means the witness has no reading encoded at this site
    matrix: list[list[int]] = [[-1] * len(apparatus.sites) for _ in all_sigla]
    siglum_index = {s: i for i, s in enumerate(all_sigla)}

    for site_idx, site_readings in enumerate(apparatus.sites):
        for reading in site_readings:
            for siglum in reading.witnesses:
                if siglum in siglum_index:
                    matrix[siglum_index[siglum]][site_idx] = reading.reading_id

    return matrix


def pars_input_format(matrix: list[list[int]], all_sigla: list[str]) -> str:
    """
    Render the numeric matrix as the plain-text input format for PARS (§3.1 step 2–3).
    PARS accepts up to 8 distinct character states; the paper restricts to major variants
    to stay within this limit (footnote 18).
    """
    n_taxa = len(all_sigla)
    n_chars = len(matrix[0]) if matrix else 0
    lines = [f"    {n_taxa}   {n_chars}"]
    for siglum, row in zip(all_sigla, matrix):
        char_string = "".join(str(v) if v >= 0 else "?" for v in row)
        lines.append(f"{siglum:<10}{char_string}")
    return "\n".join(lines)


# --- Stemma as an exploratory tool (§3.2) ---

@dataclass
class UnrootedTree:
    """
    Output of PARS + DRAWTREE: an unrooted tree (graph) of manuscript relationships.
    The paper distinguishes this from a rooted philological stemma (§3.1, Roelli 2020a).
    An unrooted tree is a 'hypothesis for a stemma' (van Zundert 2020).
    """
    nodes: set[str]                        # each node is a siglum or inferred ancestor label
    edges: set[tuple[str, str, float]]     # (node_a, node_b, branch_length)


def identify_closely_related_group(tree: UnrootedTree, candidates: list[str]) -> list[str]:
    """
    Stub: find manuscripts that cluster together in the unrooted tree.
    In §3.2, Kapitan identifies five 19th-century Icelandic manuscripts clustered near
    A587/A193, hypothesising derivation from Rafn's 1829 printed edition.
    """
    # A real implementation would traverse the tree checking branch lengths.
    # The key research move: use the cluster as a hypothesis to test by close reading.
    return [n for n in candidates if n in tree.nodes]


@dataclass
class TransmissionHypothesis:
    """
    A research question opened up by an auto-generated stemma (§3.2, §4).
    The stemma is a starting point, not the final product of investigation.
    This embodies the 'material-philological transmission studies' approach (§2.4).
    """
    cluster: list[str]                 # manuscripts suspected to be related
    proposed_exemplar: str             # siglum of suspected source
    evidence: list[str]                # textual errors, chapter divisions, etc.
    material_questions: list[str]      # manuscript context, scribal networks, geography


def build_hypothesis_from_cluster(
    cluster: list[str],
    shared_error: str,
    print_edition: str,
) -> TransmissionHypothesis:
    """
    §3.2 case study: cluster of five Icelandic mss + shared error from Rafn's edition
    → hypothesis: all derive from the printed edition, not from manuscript exemplars.
    """
    return TransmissionHypothesis(
        cluster=cluster,
        proposed_exemplar=print_edition,
        evidence=[shared_error],
        material_questions=[
            "Did printed texts carry more authority than manuscripts?",
            "What changes do scribes introduce when copying a printed edition?",
            "What other texts appear alongside this saga in these manuscripts?",
        ],
    )


# --- Methodological contrast: traditional vs. digital stemmatics ---

def manual_variant_collation_cost(n_manuscripts: int, n_variant_sites: int) -> str:
    """
    Represents the time cost of the spreadsheet method (§3.1).
    Manual assignment of numeric values to readings is error-prone and O(n*k).
    """
    ops = n_manuscripts * n_variant_sites
    return f"~{ops} manual assignments — error-prone, inconsistent"


def automated_variant_collation_cost(n_manuscripts: int, n_variant_sites: int) -> str:
    """
    The Python-script approach: extract from TEI-XML, assign values programmatically.
    Advantages listed in §4: faster, fewer errors, reproducible, reusable for editions.
    """
    return f"O({n_manuscripts} + {n_variant_sites}) — fast, consistent, reproducible"


# --- Theoretical framework alignment (§2) ---

PHILOLOGICAL_APPROACHES: dict[str, dict[str, object]] = {
    "textual_criticism": {
        "goal": "reconstruct archetype",
        "tool": "stemma as final product",
        "school": "Lachmann / Alexandrian analogy",
    },
    "uberlieferungsgeschichte": {  # transmission history
        "goal": "trace life of text through time and space",
        "tool": "stemma + synoptic editions",
        "school": "Würzburger Forschergruppe (1973)",
    },
    "material_philology": {
        "goal": "manuscript as artefact and cultural object",
        "tool": "codicology, bibliography, layout analysis",
        "school": "Nichols (1990, 1994), Cerquiglini (1989)",
    },
    "material_philological_transmission_studies": {
        "goal": "both text transmission AND materiality",    # §2.4: 'happy marriage'
        "tool": "stemma as exploratory starting point",
        "school": "Kapitan (this paper)",
    },
}


# --- Example / test ---

def test_example_workflow() -> None:
    """
    Demonstrate the four-step workflow from §3.1:
    TEI-XML encoding → Python transform → PARS matrix → visualisation hypothesis.
    """
    # Step 1: a small apparatus with 3 variant sites, 4 witnesses
    reading_a = Reading(site_id=0, reading_id=1, witnesses=["A601", "A587"])
    reading_b = Reading(site_id=0, reading_id=2, witnesses=["P67", "B4859"])
    reading_c = Reading(site_id=1, reading_id=1, witnesses=["A601", "P67"])
    reading_d = Reading(site_id=1, reading_id=2, witnesses=["A587", "B4859"])
    reading_e = Reading(site_id=2, reading_id=1, witnesses=["A601", "A587", "P67", "B4859"])

    apparatus = Apparatus(sites=[
        [reading_a, reading_b],
        [reading_c, reading_d],
        [reading_e],
    ])

    sigla = ["A601", "A587", "P67", "B4859"]

    # Step 2: transform to PARS numeric matrix
    matrix = tei_xml_to_pars_matrix(apparatus, sigla)
    assert matrix[0][0] == 1   # A601 has reading_id 1 at site 0
    assert matrix[2][0] == 2   # P67 has reading_id 2 at site 0
    assert matrix[0][2] == 1   # all witnesses share reading_id 1 at site 2

    pars_text = pars_input_format(matrix, sigla)
    assert "4   3" in pars_text  # 4 taxa, 3 characters

    # Steps 3–4 are external (PARS → DRAWTREE); output is an unrooted tree.
    # From that tree, the researcher forms transmission hypotheses:
    hyp = build_hypothesis_from_cluster(
        cluster=["L2943", "L4460", "L3795", "L2316", "J102"],
        shared_error="'Lára' misread from 'Kára' (Rafn 1829)",
        print_edition="Rafn_1829",
    )
    assert "Lára" in hyp.evidence[0]
    assert len(hyp.material_questions) > 0


# uncovered: cladistic vs. parsimony debate — PHYLIP uses maximum parsimony; the paper notes
#   limitations (Hoenen 2020b, Roos 2020) but does not implement alternative algorithms
# uncovered: CONSENSE consensus tree — averages multiple most-parsimonious trees;
#   stub omitted because it is PHYLIP-internal machinery, not the paper's contribution
# uncovered: geographic / scribal network analysis (Fig.4) — requires GIS data structures
#   outside the paper's algorithmic scope
# uncovered: contamination in stemmas — the paper notes stemmata are not always trees
#   sensu stricto but does not model contamination explicitly
