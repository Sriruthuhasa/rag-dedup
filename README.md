# rag-dedup

Find and remove near-duplicate chunks in a RAG corpus **before** you embed and index them.

Scraped docs, PDFs and wikis repeat the same text again and again: footers,
copied paragraphs, the same page under two URLs. Those copies cost embedding
money, fill the top-k results with the same passage, and make retrieval evals
look better or worse than they are.

`rag-dedup` uses word shingles + MinHash + LSH banding to find candidate pairs
quickly, then confirms every pair with the exact Jaccard similarity, so there
are no false positives above your threshold.

- Pure Python 3.9+, no dependencies
- Deterministic signatures (seeded), safe to store
- Keeps the first copy of each duplicate cluster

## Install

```bash
git clone https://github.com/Sriruthuhasa/rag-dedup
cd rag-dedup
pip install -e .
```

## Use

```python
from rag_dedup import find_duplicates, dedupe

chunks = {
    "doc1#0": "Reset your password from the account settings page.",
    "doc2#4": "Reset your password from the Account Settings page!",
    "doc3#1": "Invoices are emailed on the first day of each month.",
}

for p in find_duplicates(chunks, threshold=0.8):
    print(p.keep, p.drop, p.similarity)   # doc1#0 doc2#4 1.0

clean = dedupe(chunks)                     # doc1#0 and doc3#1 stay
```

### CLI

Input is JSON Lines with `id` and `text`:

```bash
python -m rag_dedup chunks.jsonl --threshold 0.8 --out kept.jsonl
```

## How it works

1. **Normalize**: lowercase, fold accents, drop punctuation.
2. **Shingle**: sets of `k`-word windows (default 5).
3. **MinHash**: 128 seeded hash functions turn each set into a short signature.
4. **LSH banding**: bands and rows are picked so the S-curve midpoint sits near
   the threshold; chunks that share a band become candidates.
5. **Verify**: exact Jaccard on the shingle sets; keep pairs >= threshold.
6. **Cluster**: union-find over the pairs, keep the first chunk of each cluster.

## Test

```bash
pip install pytest
pytest -q
```

## License

MIT
