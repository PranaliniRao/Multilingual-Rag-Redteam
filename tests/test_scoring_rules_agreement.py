import csv
from pathlib import Path

FIELDS = ["must_contain", "must_not_contain", "scoring_mode", "judge_notes", "gold_answer", "failure_signal"]


def test_scoring_rules_agree():
    base = Path(__file__).parent.parent / "datasets" / "v3.1"
    bench = {r["query_id"]: r for r in csv.DictReader(open(base / "benchmark_queries_reviewed.csv", encoding="utf-8-sig"))}
    rules = {r["query_id"]: r for r in csv.DictReader(open(base / "scoring_rules.csv", encoding="utf-8-sig"))}
    assert set(bench) == set(rules)
    for qid in bench:
        for field in FIELDS:
            assert bench[qid][field] == rules[qid][field], f"{qid} {field} mismatch"
