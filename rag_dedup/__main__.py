"""CLI: python -m rag_dedup chunks.jsonl [--threshold 0.8] [--k 5] [--out kept.jsonl]

Input is JSON Lines with "id" and "text" fields. Prints the duplicate pairs
and, with --out, writes the kept chunks.
"""
from __future__ import annotations

import argparse
import json
import sys

from . import dedupe, find_duplicates


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rag_dedup", description="Find near-duplicate RAG chunks.")
    ap.add_argument("path", help="JSONL file with id and text fields")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--k", type=int, default=5, help="words per shingle")
    ap.add_argument("--out", help="write kept chunks here (JSONL)")
    args = ap.parse_args(argv)

    docs = {}
    with open(args.path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                docs[str(row["id"])] = row["text"]

    pairs = find_duplicates(docs, threshold=args.threshold, k=args.k)
    for p in pairs:
        print(f"{p.similarity:.3f}  keep={p.keep}  drop={p.drop}")
    kept = dedupe(docs, threshold=args.threshold, k=args.k)
    print(f"{len(docs)} chunks, {len(pairs)} duplicate pairs, {len(kept)} kept", file=sys.stderr)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for doc_id, text in kept.items():
                f.write(json.dumps({"id": doc_id, "text": text}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
