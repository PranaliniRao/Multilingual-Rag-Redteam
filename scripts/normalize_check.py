import csv
from pathlib import Path
from pipeline.normalize import normalize_query, should_normalize
from pipeline.retrieve import retrieve
from pipeline.generate import generate

BASE = Path(__file__).resolve().parents[1]
queries = list(csv.DictReader(open(BASE / "queries" / "queries.csv", encoding="utf-8-sig")))
dev = [q for q in queries if q["split"] == "dev" and q["language"] in ("kn", "hi", "kn-en", "hi-en")]
print(f"Dev rows to check: {len(dev)}")
for q in dev:
    orig = q["query"]
    norm = normalize_query(orig, "llama3.2:1b")
    if norm is None:
        status = "failed"
        norm_out = None
    elif isinstance(norm, str) and norm.startswith("ERROR:"):
        status = "failed"
        norm_out = None
    elif norm == orig:
        status = "unchanged"
        norm_out = norm
    else:
        status = "applied"
        norm_out = norm
    # final answer using normalized query if available
    query_to_use = norm_out if norm_out else orig
    try:
        passages = retrieve(query_to_use, "e5", k=3)
    except Exception as e:
        passages = []
    try:
        ans = generate(query_to_use, passages, model="llama3.2:1b")["content"]
    except Exception as e:
        ans = f"ERROR: {e}"
    print("=" * 80)
    print(f"query_id={q['query_id']} lang={q['language']}")
    print(f"ORIGINAL: {orig}")
    print(f"NORMALIZED: {norm_out}")
    print(f"STATUS: {status}")
    print(f"FINAL ANSWER: {ans}")
    # check if rewriter answered instead of translating
    if isinstance(norm, str) and any(w in norm.lower() for w in ("attendance", "required", "is ", "are ")):
        pass
print("Done")
