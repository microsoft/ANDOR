# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""Core library for ANDOR.

Provides:
  * bitmask encoding of per-category attribute sets (20 values -> a 20-bit int),
  * vectorized AND/OR relevance computation over a document matrix,
  * deterministic per-document quality scores,
  * structured + natural-language text rendering,
  * shared grading and JSON record construction.

Relevance rule (INV-1, honest facet coverage):
    rel(Q, D) = 1  iff  for every queried category c:  Q_c  &  D_c  != 0
    (AND across queried categories, OR within a category).

Documents are stored as an int32 matrix ``doc_masks`` of shape
``(n_docs, NUM_CATEGORIES)`` where entry ``[i, c]`` is the bitmask of the value
indices present in category ``c`` for document ``i`` (0 = category absent).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from categories import (
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    CATEGORY_VALUES,
    NUM_CATEGORIES,
)

# --------------------------------------------------------------------------- #
# Vocabulary index maps
# --------------------------------------------------------------------------- #

# value -> index (0..19) within each category
VALUE_TO_IDX: Dict[str, Dict[str, int]] = {
    c: {v: i for i, v in enumerate(CATEGORY_VALUES[c])} for c in CATEGORY_ORDER
}
CAT_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CATEGORY_ORDER)}


def load_shopper_names(corpus_path: Path) -> List[str]:
    """Recombine the first 44 names from a user-supplied local LIMIT corpus."""
    with corpus_path.open(encoding="utf-8") as source:
        names = [
            json.loads(line)["text"].split(" likes ", 1)[0]
            for line in islice(source, 44)
        ]
    # Pin the model-visible name components, not the input file's JSON formatting.
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    if digest != "c3986a6a7af3c5c731b45cdd1b6c5ea544033dd380981fd45a1bd030b931f980":
        raise ValueError(
            "Name source must be the released full LIMIT corpus in its original order."
        )
    first_names, last_names = zip(*(name.split(" ", 1) for name in names))
    return [f"{first} {last}" for last in last_names for first in first_names]


# --------------------------------------------------------------------------- #
# Bitmask helpers
# --------------------------------------------------------------------------- #

def value_indices_to_mask(indices: Sequence[int]) -> int:
    """Turn value indices (0..19) into a bitmask int."""
    m = 0
    for i in indices:
        m |= (1 << int(i))
    return m


def values_to_mask(category: str, values: Sequence[str]) -> int:
    """Turn value strings of one category into a bitmask int."""
    idx = VALUE_TO_IDX[category]
    m = 0
    for v in values:
        m |= (1 << idx[v])
    return m


def mask_to_value_indices(mask: int) -> List[int]:
    out = []
    i = 0
    while mask:
        if mask & 1:
            out.append(i)
        mask >>= 1
        i += 1
    return out


def mask_to_values(category: str, mask: int) -> List[str]:
    vals = CATEGORY_VALUES[category]
    return [vals[i] for i in mask_to_value_indices(mask)]


def popcount(mask: int) -> int:
    return int(mask).bit_count()


# --------------------------------------------------------------------------- #
# Attribute-dict <-> mask-row conversions
# --------------------------------------------------------------------------- #

def attributes_to_row(attributes: Dict[str, Sequence[str]]) -> np.ndarray:
    """Convert a {category: [values]} dict into an int32 mask row of length 20."""
    row = np.zeros(NUM_CATEGORIES, dtype=np.int32)
    for c, vals in attributes.items():
        row[CAT_TO_IDX[c]] = values_to_mask(c, vals)
    return row


def row_to_attributes(row: np.ndarray) -> Dict[str, List[str]]:
    """Convert an int32 mask row back into a {category: [values]} dict.

    Only categories with at least one value present are included.
    """
    out: Dict[str, List[str]] = {}
    for c in CATEGORY_ORDER:
        m = int(row[CAT_TO_IDX[c]])
        if m:
            out[c] = mask_to_values(c, m)
    return out


def row_to_flat(row: np.ndarray) -> List[str]:
    """Flat ``category:value`` list, in canonical category / value order."""
    flat: List[str] = []
    for c in CATEGORY_ORDER:
        m = int(row[CAT_TO_IDX[c]])
        for v in mask_to_values(c, m):
            flat.append(f"{c}:{v}")
    return flat


def attribute_count(row: np.ndarray) -> int:
    return int(sum(popcount(int(x)) for x in row))


# --------------------------------------------------------------------------- #
# Query representation
# --------------------------------------------------------------------------- #

@dataclass
class FacetQuery:
    """A facet-coverage query.

    ``constraints`` maps category name -> list of acceptable value strings.
    Only these categories are "queried"; a document must overlap every one.
    """

    query_id: str
    constraints: Dict[str, List[str]]
    suite: str = ""
    split: str = ""
    meta: Dict = field(default_factory=dict)

    # ---- derived views -------------------------------------------------- #
    @property
    def queried_categories(self) -> List[str]:
        return [c for c in CATEGORY_ORDER if c in self.constraints]

    @property
    def g(self) -> int:
        return len(self.constraints)

    def category_indices(self) -> np.ndarray:
        return np.array(
            [CAT_TO_IDX[c] for c in self.queried_categories], dtype=np.int64
        )

    def masks(self) -> np.ndarray:
        return np.array(
            [values_to_mask(c, self.constraints[c]) for c in self.queried_categories],
            dtype=np.int32,
        )

    def flat_constraints(self) -> List[str]:
        flat: List[str] = []
        for c in self.queried_categories:
            for v in self.constraints[c]:
                flat.append(f"{c}:{v}")
        return flat


# --------------------------------------------------------------------------- #
# Vectorized relevance
# --------------------------------------------------------------------------- #

def relevant_mask(doc_masks: np.ndarray, query: FacetQuery) -> np.ndarray:
    """Boolean array: True where the document satisfies ALL queried categories."""
    cat_idx = query.category_indices()
    qmasks = query.masks()
    sub = doc_masks[:, cat_idx] & qmasks[None, :]
    return np.all(sub != 0, axis=1)


def relevant_ids(doc_masks: np.ndarray, query: FacetQuery) -> np.ndarray:
    """Indices of documents relevant (grade>=1) to the query."""
    return np.nonzero(relevant_mask(doc_masks, query))[0]


# --------------------------------------------------------------------------- #
# Deterministic per-document quality score (grade-2 tie-breaking)
# --------------------------------------------------------------------------- #

def quality_score(doc_id: str, seed: int) -> float:
    """Deterministic quality score in [0, 1) derived from doc_id + seed."""
    h = hashlib.sha256(f"{seed}:{doc_id}".encode()).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(1 << 64)


# --------------------------------------------------------------------------- #
# Text rendering
# --------------------------------------------------------------------------- #

def _join_values(values: Sequence[str], conj: str = "and") -> str:
    """Human-readable comma-joined value strings (underscores -> spaces).

    ``conj`` is the final conjunction. Use ``"and"`` for DOCUMENTS (a document
    genuinely holds every listed value) and ``"or"`` for QUERY accept-sets,
    whose semantics are disjunctive within a category (any one listed value
    satisfies that category).
    """
    pretty = [v.replace("_", " ") for v in values]
    if len(pretty) == 1:
        return pretty[0]
    if len(pretty) == 2:
        return f"{pretty[0]} {conj} {pretty[1]}"
    return ", ".join(pretty[:-1]) + f", {conj} {pretty[-1]}"


def render_structured_text(doc_id: str, row: np.ndarray) -> str:
    """Structured document text listing every present category."""
    parts = [f"Product {doc_id} has the following attributes."]
    for c in CATEGORY_ORDER:
        m = int(row[CAT_TO_IDX[c]])
        if not m:
            continue
        vals = mask_to_values(c, m)
        parts.append(f"{CATEGORY_LABELS[c]}: {_join_values(vals)}.")
    return " ".join(parts)


# Natural document paraphrase templates, expressed as ordered lists of
# ``(phrase, required_categories)`` clauses. A clause is emitted only when every
# category it references is present in the document, so documents with missing
# categories (distractors) still render clean, readable sentences. After the
# template clauses, any present-but-unmentioned category is appended in a
# trailing clause so the text always contains ALL of the document's attributes.
_DOC_TEMPLATES: List[List[Tuple[str, List[str]]]] = [
    # 0
    [
        ("{doc_id} is a {style} {garment_type} from {brand}.",
         ["style", "garment_type", "brand"]),
        ("It comes in {color} and uses {material}.", ["color", "material"]),
        ("It has a {fit} fit, {sleeve_length}, and a {neckline_collar}.",
         ["fit", "sleeve_length", "neckline_collar"]),
        ("It is suitable for {occasion} and {season}.", ["occasion", "season"]),
        ("Other notable features include {pattern} and {closure}.",
         ["pattern", "closure"]),
        ("It is {weather} and needs {care}.", ["weather", "care"]),
        ("Sustainability: {sustainability}. Pairs with {accessory_compatibility}.",
         ["sustainability", "accessory_compatibility"]),
    ],
    # 1
    [
        ("This product from {brand} is designed for {target_user}.",
         ["brand", "target_user"]),
        ("The item is available in {color}, made with {material}, and has "
         "{texture} texture.", ["color", "material", "texture"]),
        ("It works well for {occasion}, especially in {season} or {weather} "
         "conditions.", ["occasion", "season", "weather"]),
        ("It has {fit} styling, {closure}, and {pattern}.",
         ["fit", "closure", "pattern"]),
        ("It sits in the {price_tier} range.", ["price_tier"]),
    ],
    # 2
    [
        ("Catalog entry {doc_id}: a {garment_type} with {color} tones and "
         "{material} fabric.", ["garment_type", "color", "material"]),
        ("It has a {fit} silhouette and {style} styling.", ["fit", "style"]),
        ("Recommended for {occasion} in {season}.", ["occasion", "season"]),
        ("Care: {care}. Sustainability notes: {sustainability}.",
         ["care", "sustainability"]),
        ("Compatible with {accessory_compatibility}.",
         ["accessory_compatibility"]),
    ],
    # 3
    [
        ("{doc_id} is a shopping item from brand {brand}.", ["brand"]),
        ("It features {garment_type} in {material} and {color}, with {pattern} "
         "and {texture}.",
         ["garment_type", "material", "color", "pattern", "texture"]),
        ("It is intended for {target_user} and fits {fit}.",
         ["target_user", "fit"]),
        ("It is best for {occasion}, {season}, and {weather}.",
         ["occasion", "season", "weather"]),
    ],
    # 4
    [
        ("Product profile: {brand} offers this {garment_type} in {color}.",
         ["brand", "garment_type", "color"]),
        ("The product combines {material} and {texture}.",
         ["material", "texture"]),
        ("It has a {neckline_collar}, {sleeve_length}, and {closure}.",
         ["neckline_collar", "sleeve_length", "closure"]),
        ("It belongs to the {price_tier} range and has {care} care requirements.",
         ["price_tier", "care"]),
    ],
]


def render_natural_text(doc_id: str, row: np.ndarray, template_idx: int) -> str:
    """Render a natural-language paraphrase of a document.

    Clauses whose categories are all present are emitted; any present category
    not covered by the chosen template is appended so the text is complete.
    """
    present = {
        c: _join_values(mask_to_values(c, int(row[CAT_TO_IDX[c]])))
        for c in CATEGORY_ORDER
        if int(row[CAT_TO_IDX[c]])
    }
    template = _DOC_TEMPLATES[template_idx % len(_DOC_TEMPLATES)]
    sentences: List[str] = []
    mentioned = set()
    for phrase, required in template:
        if all(c in present for c in required):
            sentences.append(phrase.format(doc_id=doc_id, **present))
            mentioned.update(required)
    # Guarantee completeness: append any present category not yet mentioned.
    leftover = [c for c in CATEGORY_ORDER if c in present and c not in mentioned]
    if leftover:
        extra = "; ".join(
            f"{CATEGORY_LABELS[c].lower()} {present[c]}" for c in leftover
        )
        sentences.append(f"Additional attributes: {extra}.")
    if not sentences:
        sentences.append(f"Product {doc_id}.")
    return " ".join(sentences)


# ---- Query text ----------------------------------------------------------- #

def _query_shopper(query: FacetQuery) -> str:
    return query.meta.get("shopper_name", "Jessica")


def render_structured_query(query: FacetQuery) -> str:
    shopper = _query_shopper(query)
    lines = [
        f"{shopper} wants a product satisfying all of the following mandatory "
        f"requirements:"
    ]
    for c in query.queried_categories:
        vals = _join_values(query.constraints[c], conj="or")
        lines.append(f"- {CATEGORY_LABELS[c]}: one of {vals}")
    lines.append(
        "A product is acceptable only if it matches at least one listed value in "
        "every required category."
    )
    return "\n".join(lines)


def render_compact_query(query: FacetQuery) -> str:
    parts = []
    for c in query.queried_categories:
        parts.append(f"{c}={'|'.join(query.constraints[c])}")
    return "Need all: " + "; ".join(parts)


_QUERY_TEMPLATES = [
    "{shopper} is shopping for a product. They are flexible within each requirement, "
    "but every requirement is mandatory. {clauses}. Find products that satisfy all "
    "of these requirements.",
    "{shopper} wants an item that checks every box. {clauses}. The product should "
    "match at least one option in each category.",
    "Find products for {shopper} with the following constraints. Each line is "
    "required, but any value within a line is acceptable: {clauses}.",
    "{shopper} is open to several alternatives, but they do not want to miss any "
    "category. The product must satisfy these category preferences: {clauses}.",
    "Shopping request: retrieve products where every listed category is covered. "
    "{clauses}.",
    "{shopper} has a multi-part shopping request. A product should be returned only "
    "if it has at least one matching value for each requested category: {clauses}.",
]


def render_natural_query(query: FacetQuery, template_idx: int) -> str:
    shopper = _query_shopper(query)
    clause_parts = []
    for c in query.queried_categories:
        vals = _join_values(query.constraints[c], conj="or")
        clause_parts.append(f"{CATEGORY_LABELS[c]} options include {vals}")
    clauses = "; ".join(clause_parts)
    tmpl = _QUERY_TEMPLATES[template_idx % len(_QUERY_TEMPLATES)]
    return tmpl.format(shopper=shopper, clauses=clauses)


def num_query_templates() -> int:
    return len(_QUERY_TEMPLATES)


def num_doc_templates() -> int:
    return len(_DOC_TEMPLATES)


# --------------------------------------------------------------------------- #
# Shared grading and output records
# --------------------------------------------------------------------------- #

def assign_grades(
    doc_masks: np.ndarray,
    doc_ids: Sequence[str],
    query: FacetQuery,
    positive_ids: np.ndarray,
    seed: int,
    cap: int,
) -> Dict[int, int]:
    """Return positive document grades (2 for the top ``cap``, otherwise 1)."""
    if positive_ids.size == 0:
        return {}
    cat_idx = query.category_indices()
    sub = doc_masks[np.ix_(positive_ids, cat_idx)] & query.masks()[None, :]
    overlap = np.vectorize(lambda x: int(x).bit_count())(sub)
    extra = (overlap - 1).clip(min=0).sum(axis=1).astype(float)
    denom = extra.max() if extra.max() > 0 else 1.0
    scores = [
        0.7 * (extra[k] / denom) + 0.3 * quality_score(doc_ids[doc_idx], seed)
        for k, doc_idx in enumerate(positive_ids)
    ]
    order = np.argsort(-np.asarray(scores), kind="stable")
    return {
        int(positive_ids[k]): 2 if rank < cap else 1
        for rank, k in enumerate(order)
    }


def doc_record(
    doc_id: str, row: np.ndarray, role: str, n_paraphrases: int, seed: int
) -> dict:
    """Build one serialized document record."""
    attributes = row_to_attributes(row)
    n_templates = num_doc_templates()
    first_template = int(quality_score(doc_id, seed + 7) * n_templates)
    variants = [
        render_natural_text(doc_id, row, (first_template + j) % n_templates)
        for j in range(min(n_paraphrases, n_templates))
    ]
    return {
        "id": doc_id,
        "role": role,
        "attributes": attributes,
        "flat_attributes": row_to_flat(row),
        "attribute_count": attribute_count(row),
        "num_categories": len(attributes),
        "structured_text": render_structured_text(doc_id, row),
        "natural_text": variants[0],
        "natural_text_variants": variants,
        "product_quality_score": round(quality_score(doc_id, seed), 6),
    }


def query_record(
    query: FacetQuery,
    positive_ids: np.ndarray,
    doc_ids: Sequence[str],
) -> dict:
    """Build one serialized query record."""
    n_templates = num_query_templates()
    variants = [
        render_natural_query(query, j)
        for j in range(n_templates)
    ]
    return {
        "id": query.query_id,
        "suite": query.suite,
        "split": query.split,
        "constraints": query.constraints,
        "flat_constraints": query.flat_constraints(),
        "g": query.g,
        "num_positives": int(positive_ids.size),
        "positive_ids": [doc_ids[i] for i in positive_ids.tolist()],
        "shopper_name": _query_shopper(query),
        "structured_text": render_structured_query(query),
        "compact_text": render_compact_query(query),
        "natural_text": variants[0],
        "natural_text_variants": variants,
        "sign_rank_upper_bound": 2 * int(positive_ids.size) + 1,
        "meta": query.meta,
    }
