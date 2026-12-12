import json

import pytest

from rag_dedup import MinHasher, dedupe, find_duplicates, jaccard, normalize, shingles
from rag_dedup.__main__ import main

BASE = (
    "Retrieval augmented generation grounds a language model in documents "
    "fetched at query time so answers can cite real sources and stay current "
    "without retraining the model on new data every week"
)


def test_normalize_folds_case_accents_punctuation():
    assert normalize("Café, RÉSUMÉ!!  ok") == "cafe resume ok"


def test_shingles_basic_and_short_text():
    assert shingles("a b c d", k=2) == {"a b", "b c", "c d"}
    assert shingles("only two", k=5) == {"only two"}
    assert shingles("   ", k=3) == set()
    with pytest.raises(ValueError):
        shingles("x", k=0)


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 0.0


def test_minhash_estimate_close_to_true_jaccard():
    a = shingles(BASE, 3)
    b = shingles(BASE.replace("every week", "every single month"), 3)
    h = MinHasher(num_perm=256)
    est = MinHasher.estimate(h.signature(a), h.signature(b))
    assert abs(est - jaccard(a, b)) < 0.1


def test_signature_is_deterministic():
    s = shingles(BASE)
    assert MinHasher(seed=3).signature(s) == MinHasher(seed=3).signature(s)


def test_find_duplicates_flags_near_copy_only():
    docs = {
        "c1": BASE,
        "c2": BASE.upper() + "!!",  # same text, different case/punctuation
        "c3": "Kubernetes schedules containers across a cluster of worker nodes "
        "and restarts them when health checks fail",
    }
    pairs = find_duplicates(docs, threshold=0.8)
    assert len(pairs) == 1
    assert (pairs[0].keep, pairs[0].drop) == ("c1", "c2")
    assert pairs[0].similarity == 1.0


def test_threshold_controls_matches():
    edited = BASE.replace("cite real sources", "point to the original pages")
    docs = {"a": BASE, "b": edited}
    sim = jaccard(shingles(BASE), shingles(edited))
    assert 0.3 < sim < 0.9
    assert find_duplicates(docs, threshold=0.95) == []
    assert len(find_duplicates(docs, threshold=max(sim - 0.05, 0.05))) == 1


def test_dedupe_keeps_first_of_each_cluster():
    docs = {
        "x1": BASE,
        "x2": BASE + " ",
        "x3": BASE.lower(),
        "y1": "Completely different text about vector databases and index tuning for fast search",
    }
    kept = dedupe(docs)
    assert list(kept) == ["x1", "y1"]


def test_invalid_threshold():
    with pytest.raises(ValueError):
        find_duplicates({"a": "x"}, threshold=0)


def test_cli(tmp_path, capsys):
    src = tmp_path / "chunks.jsonl"
    out = tmp_path / "kept.jsonl"
    rows = [{"id": 1, "text": BASE}, {"id": 2, "text": BASE + "."}, {"id": 3, "text": "other text here"}]
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert main([str(src), "--out", str(out)]) == 0
    captured = capsys.readouterr()
    assert "keep=1  drop=2" in captured.out
    kept = [json.loads(l)["id"] for l in out.read_text(encoding="utf-8").splitlines()]
    assert kept == ["1", "3"]
