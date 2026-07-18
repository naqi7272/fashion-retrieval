"""Rule-based query decomposition.

CLIP text embeddings behave close to a bag of words, so "red tie and
white shirt" lands almost on top of "white tie and red shirt". Scoring
the full query once can't separate the two, but scoring each bound
sub-phrase separately can: an image of a white tie + red shirt scores
poorly on the sub-phrase "a red tie", which drags its mean sub-score
down. parse_query() splits a query into such phrases using small
colour/garment/context lexicons: no spaCy or model download needed,
and an LLM parser could replace it later without touching the rest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

COLORS = {
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "black",
    "white", "grey", "gray", "brown", "beige", "navy", "maroon", "teal",
    "olive", "cream", "khaki", "burgundy", "lavender", "mustard", "bright",
    "dark", "light", "pastel", "neon",
}

GARMENTS = {
    "shirt", "t-shirt", "tshirt", "tee", "blouse", "top", "sweater",
    "hoodie", "jacket", "blazer", "coat", "raincoat", "overcoat", "suit",
    "tie", "bowtie", "dress", "skirt", "jeans", "pants", "trousers",
    "shorts", "chinos", "sneakers", "shoes", "boots", "heels", "scarf",
    "hat", "cap", "cardigan", "vest", "polo", "button-down", "outfit",
    "attire", "uniform", "gown", "leggings", "sweatshirt",
}

# places -> "a photo taken in a <place>"
PLACES = {
    "modern office", "office", "workplace", "living room", "formal setting",
    "park", "street", "city street", "sidewalk", "garden", "home", "cafe",
    "restaurant", "beach", "city", "urban street",
}

# things the subject sits/stands on -> "a person on a <surface>"
SURFACES = {"park bench", "bench", "sofa", "couch", "steps"}

# styles -> "a <style> outfit"
STYLES = {
    "formal", "casual", "professional", "business",
    "weekend", "smart casual", "streetwear", "elegant",
}

# actions -> "a person <action>"
ACTIONS = {"sitting", "standing", "walking", "running"}

CONTEXTS = PLACES | SURFACES | STYLES | ACTIONS  # for attribute keyword matching


@dataclass
class ParsedQuery:
    original: str
    garment_phrases: List[str] = field(default_factory=list)  # e.g. "a red tie"
    context_phrases: List[str] = field(default_factory=list)  # e.g. "a formal setting"
    attributes: List[str] = field(default_factory=list)       # flat keyword list

    @property
    def subphrases(self) -> List[str]:
        return self.garment_phrases + self.context_phrases


def _window_phrases(tokens: List[str], anchors: set, max_left: int = 2) -> List[str]:
    """Extract '<up to max_left modifiers> <anchor>' phrases around anchor words."""
    phrases = []
    for i, tok in enumerate(tokens):
        if tok in anchors:
            left = max(0, i - max_left)
            # keep only modifier-ish tokens (colours / adjectives) on the left
            mods = [t for t in tokens[left:i] if t in COLORS or t.endswith("al") or t in CONTEXTS]
            phrase = " ".join(mods + [tok]).strip()
            phrases.append(f"a person wearing a {phrase}" if tok in GARMENTS else phrase)
    return phrases


def parse_query(query: str) -> ParsedQuery:
    q = query.lower().strip()
    tokens = re.findall(r"[a-z\-]+", q)

    garment_phrases = _window_phrases(tokens, GARMENTS)

    # context phrases: longest match first, each source word consumed once
    context_phrases: List[str] = []
    consumed = set()

    def try_add(term: str, template: str):
        if term in q and not any(term in c for c in consumed):
            consumed.add(term)
            context_phrases.append(template.format(term))

    for surface in sorted(SURFACES, key=len, reverse=True):
        try_add(surface, "a person on a {}")
    for place in sorted(PLACES, key=len, reverse=True):
        try_add(place, "a photo taken in a {}")
    for style in sorted(STYLES, key=len, reverse=True):
        try_add(style, "a {} outfit")
    for action in ACTIONS:
        try_add(action, "a person {}")

    attributes = [t for t in tokens if t in COLORS or t in GARMENTS or t in CONTEXTS]

    parsed = ParsedQuery(
        original=query,
        garment_phrases=list(dict.fromkeys(garment_phrases)),
        context_phrases=list(dict.fromkeys(context_phrases))[:3],
        attributes=list(dict.fromkeys(attributes)),
    )
    # nothing matched the lexicons -> just score the full query
    if not parsed.subphrases:
        parsed.garment_phrases = [query]
    return parsed


def attribute_overlap(parsed: ParsedQuery, caption: str) -> float:
    """Fraction of query attribute keywords present in the stored caption."""
    if not parsed.attributes or not caption:
        return 0.0
    cap = caption.lower()
    hits = sum(1 for a in parsed.attributes if a in cap)
    return hits / len(parsed.attributes)
