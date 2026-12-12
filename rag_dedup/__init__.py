"""rag-dedup: find near-duplicate chunks in a RAG corpus before indexing.

Duplicate chunks waste embedding cost, crowd the top-k results with the same
text, and skew evals. This module uses word shingles, MinHash signatures and
LSH banding to find candidate pairs fast, then confirms each pair with the
exact Jaccard similarity.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple

__all__ = [
    "normalize",
    "shingles",
    "jaccard",
    "MinHasher",
    "DuplicatePair",
    "find_duplicates",
    "dedupe",
]

__version__ = "0.1.0"

_WORD = re.compile(r"[a-z0-9]+")
_MERSENNE = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


def normalize(text: str) -> str:
    """Lowercase, fold accents and squeeze punctuation/whitespace."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(_WORD.findall(text.lower()))


def shingles(text: str, k: int = 5) -> Set[str]:
    """Return the set of k-word shingles of the normalized text.

    Texts shorter than k words give one shingle with all their words, so short
    chunks can still match each other.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    words = normalize(text).split()
    if not words:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    """Exact Jaccard similarity of two sets (two empty sets count as 0)."""
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _h32(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "big")


class MinHasher:
    """MinHash signatures with ``num_perm`` universal hash functions.

    Deterministic for a given ``seed`` so signatures can be stored and compared
    across runs.
    """

    def __init__(self, num_perm: int = 128, seed: int = 7) -> None:
        if num_perm < 1:
            raise ValueError("num_perm must be >= 1")
        self.num_perm = num_perm
        params: List[Tuple[int, int]] = []
        state = seed
        for _ in range(num_perm):
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            a = (state >> 3) % (_MERSENNE - 1) + 1
            state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            b = (state >> 3) % _MERSENNE
            params.append((a, b))
        self._params = params

    def signature(self, items: Iterable[str]) -> Tuple[int, ...]:
        hashes = [_h32(x) for x in items]
        if not hashes:
            return tuple([_MAX_HASH] * self.num_perm)
        return tuple(
            min(((a * h + b) % _MERSENNE) & _MAX_HASH for h in hashes)
            for a, b in self._params
        )

    @staticmethod
    def estimate(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
        """Estimated Jaccard similarity from two signatures."""
        if len(sig_a) != len(sig_b):
            raise ValueError("signatures must have the same length")
        return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


@dataclass(frozen=True)
class DuplicatePair:
    keep: str
    drop: str
    similarity: float


def _bands_for(num_perm: int, threshold: float) -> Tuple[int, int]:
    """Pick (bands, rows) with bands*rows <= num_perm whose S-curve
    midpoint (1/b)^(1/r) is closest to the threshold."""
    best = (1, num_perm)
    best_err = float("inf")
    for r in range(1, num_perm + 1):
        b = num_perm // r
        if b < 1:
            break
        err = abs((1.0 / b) ** (1.0 / r) - threshold)
        if err < best_err:
            best, best_err = (b, r), err
    return best


def find_duplicates(
    docs: Dict[str, str],
    threshold: float = 0.8,
    k: int = 5,
    num_perm: int = 128,
    seed: int = 7,
) -> List[DuplicatePair]:
    """Find pairs of near-duplicate docs.

    ``docs`` maps an id to its text; dict order decides which copy is kept
    (the first one seen). Returns confirmed pairs with exact Jaccard >=
    ``threshold``, sorted by similarity (highest first).
    """
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    hasher = MinHasher(num_perm=num_perm, seed=seed)
    bands, rows = _bands_for(num_perm, threshold)
    order = {doc_id: i for i, doc_id in enumerate(docs)}
    sets = {doc_id: shingles(text, k) for doc_id, text in docs.items()}

    buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
    for doc_id, sh in sets.items():
        if not sh:
            continue
        sig = hasher.signature(sh)
        for band in range(bands):
            key = (band, sig[band * rows : (band + 1) * rows])
            buckets.setdefault(key, []).append(doc_id)

    candidates: Set[Tuple[str, str]] = set()
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = sorted((ids[i], ids[j]), key=order.__getitem__)
                candidates.add((a, b))

    pairs = []
    for a, b in candidates:
        sim = jaccard(sets[a], sets[b])
        if sim >= threshold:
            pairs.append(DuplicatePair(keep=a, drop=b, similarity=round(sim, 4)))
    pairs.sort(key=lambda p: (-p.similarity, order[p.keep], order[p.drop]))
    return pairs


def dedupe(docs: Dict[str, str], threshold: float = 0.8, k: int = 5, **kw) -> Dict[str, str]:
    """Return ``docs`` without near-duplicates, keeping the first copy of each
    cluster (union-find over the confirmed pairs)."""
    parent = {d: d for d in docs}
    order = {d: i for i, d in enumerate(docs)}

    def root(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in find_duplicates(docs, threshold=threshold, k=k, **kw):
        ra, rb = root(p.keep), root(p.drop)
        if ra != rb:
            first, second = sorted((ra, rb), key=order.__getitem__)
            parent[second] = first
    return {d: t for d, t in docs.items() if root(d) == d}
