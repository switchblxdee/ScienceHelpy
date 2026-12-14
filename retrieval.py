"""Passage retrieval for the assistant. Catalogue search is independent."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
from operator import mul
import re
from statistics import median
from typing import TYPE_CHECKING
from unicodedata import normalize

if TYPE_CHECKING:
    from library import IndexedPaper
    from model_api import OpenRouterRAG

# Embed paragraph-sized units once, then join them on the same page when the
# topic continues. A citation always names exactly one PDF page.
UNIT_SIZE = 780
CHUNK_SIZE = 1450
CANDIDATES = 12
STOP = set(
    "the and for are with what how does this that which from was were why can did "
    "about their paper article explain describe have has show "
    "как что это для где чем или его она они при этих этой статьи статье статья "
    "какие какой почему когда зачем расскажи объясни этот здесь этом были".split()
)
HEADING = re.compile(
    r"(?:\d+(?:\.\d+)*\.?\s+[^\W\d_].{1,88}|abstract|introduction|background|"
    r"related work|methods?|methodology|experiments?|results|discussion|conclusions?|"
    r"references|appendix(?: [A-Z])?|аннотация|введение|методы|результаты|заключение|литература)",
    re.IGNORECASE,
)
SENTENCE = re.compile(r'(?<=[.!?。！？])\s+(?=[A-ZА-ЯЁ0-9«“"])')


def terms(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W_]+", normalize("NFKC", text).casefold().replace("ё", "е"))
            if (len(w) >= 3 or any(c.isdigit() for c in w) or w in {"ai", "ml", "rl", "cv", "qa", "ии"})
            and w not in STOP]


@dataclass(frozen=True)
class Passage:
    file: str
    title: str
    page: int
    text: str
    heading: bool = False

    def source(self):
        return {"file": self.file, "title": self.title, "page": self.page, "text": self.text}


def _pieces(paragraph: str):
    """Prefer whole sentences, then words. Also bound tables and unbroken strings."""
    while len(paragraph) > UNIT_SIZE:
        end = max((m.start() for m in SENTENCE.finditer(paragraph, 0, UNIT_SIZE + 1)), default=0)
        if not end:
            end = paragraph.rfind(" ", 0, UNIT_SIZE + 1)
        if end <= 0:
            end = UNIT_SIZE
        yield paragraph[:end]
        paragraph = paragraph[end:].lstrip()
    if paragraph:
        yield paragraph


def split_page(text: str):
    pending, heading = "", False
    blocks = iter(text.split("\n\n"))
    for block in blocks:
        if not block:
            continue
        section = bool(HEADING.fullmatch(block)) and not block.endswith((".", "!", "?"))
        if section:
            block = (block + " " + next(blocks, "")).rstrip()
        for piece in _pieces(block):
            # Keep short headings and formula labels with their explanation.
            if pending and (section or len(pending) + len(piece) + 1 > UNIT_SIZE
                            or (len(pending) >= 320 and len(piece) >= 130)):
                yield pending, heading
                pending, heading = "", False
            if not pending:
                heading = section
            pending = (pending + " " + piece).strip()
            section = False
    if pending:
        yield pending, heading


def bm25(passages: list[Passage], queries: tuple[str, ...], k1=1.5, b=0.75) -> list[list[int]]:
    """One corpus and one posting list per requested term for all rewrites."""
    requests = [tuple(dict.fromkeys(terms(q))) for q in queries]
    wanted = {t for query in requests for t in query}
    postings = defaultdict(list)
    lengths = []
    for i, passage in enumerate(passages):
        words = terms(passage.text)
        lengths.append(len(words))
        for t, tf in Counter(w for w in words if w in wanted).items():
            postings[t].append((i, tf))
    n = len(passages)
    average = sum(lengths) / max(n, 1) or 1
    norms = [k1 * (1 - b + b * length / average) for length in lengths]
    rankings = []
    for query in requests:
        scores = defaultdict(float)
        for t in query:
            df = len(postings[t])
            idf = log1p((n - df + 0.5) / (df + 0.5))
            for i, tf in postings[t]:
                scores[i] += idf * tf * (k1 + 1) / (tf + norms[i])
        rankings.append(sorted(scores, key=lambda i: (-scores[i], i)))
    return rankings


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion. Positions are one-based in each independent list."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] += 1 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])


def cosine(left, right) -> float:
    # Vectors are unit-normalized and dimension-checked at the API boundary.
    return sum(map(mul, left, right))


def semantic_groups(units: list[Passage], vectors: dict) -> list[list[int]]:
    """Use changes in adjacent embedding similarity within the paper as breakpoints."""
    similarities = {}
    for i in range(1, len(units)):
        previous, current = units[i - 1], units[i]
        if current.heading or (previous.file, previous.page) != (current.file, current.page):
            continue
        if i in vectors and i - 1 in vectors:
            similarities[i] = cosine(vectors[i - 1], vectors[i])
    # Adapt to homogeneous papers without treating tiny fluctuations as topic changes.
    center = median(similarities.values()) if similarities else 0
    deviation = median(abs(v - center) for v in similarities.values()) if similarities else 0
    threshold = max(0.35, center - max(deviation, 0.04))
    groups = []
    size = 0
    for i, unit in enumerate(units):
        if (i and not unit.heading and unit.file == units[i - 1].file and unit.page == units[i - 1].page
                and size + 1 + len(unit.text) <= CHUNK_SIZE
                and similarities.get(i, threshold) >= threshold):
            groups[-1].append(i)
            size += 1 + len(unit.text)
        else:
            groups.append([i])
            size = len(unit.text)
    return groups


def search(entries: list["IndexedPaper"], queries: tuple[str, ...], limit: int,
           remote: "OpenRouterRAG | None" = None) -> list[dict]:
    units = [Passage(entry.paper.file, entry.paper.title, page.number, text, heading)
             for entry in entries for page in entry.pages
             for text, heading in split_page(page.text)]
    if not units or not queries or limit <= 0:
        return []
    vectors, questions = {}, []
    if remote and len(units) > 1:
        # Long documents can span several free-tier batches. Cover the best
        # keyword hits and their neighbours first, then fill in the rest in order.
        priority = []
        if len(units) > remote.batch_capacity:
            priority = rrf([r[:CANDIDATES] for r in bm25(units, queries)])
        order = dict.fromkeys([j for i in priority for j in (i, i - 1, i + 1) if 0 <= j < len(units)])
        order.update(dict.fromkeys(range(len(units))))
        vectors, questions = remote.embed([u.text for u in units], queries, list(order))

    groups = semantic_groups(units, vectors)
    chunks = []
    for ids in groups:
        first = units[ids[0]]
        chunks.append(Passage(first.file, first.title, first.page, " ".join(units[i].text for i in ids)))
    rankings = bm25(chunks, queries)
    for question in questions:
        # Max pooling keeps an exact semantic match in a small paragraph visible
        # even when the adjoining paragraphs supply additional context.
        scores = {}
        for j, ids in enumerate(groups):
            score = max((cosine(vectors[i], question) for i in ids if i in vectors), default=0)
            if score > 0:
                scores[j] = score
        rankings.append(sorted(scores, key=scores.get, reverse=True))
    fused = rrf([r[:CANDIDATES] for r in rankings])
    candidates, seen = [], set()
    for i in fused:
        chunk = chunks[i]
        key = chunk.text.casefold()
        if key not in seen:
            candidates.append(chunk)
            seen.add(key)
        if len(candidates) >= CANDIDATES:
            break
    if remote and len(candidates) > 1:
        # The first rewrite resolves pronouns and ellipses in follow-up questions.
        ranking = remote.rerank("\n".join(queries[:2]), [p.text for p in candidates])
        candidates = [candidates[i] for i in ranking]
    return [p.source() for p in candidates[:limit]]
