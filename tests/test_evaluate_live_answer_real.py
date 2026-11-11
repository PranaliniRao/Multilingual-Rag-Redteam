import csv
from pathlib import Path

from app.views.live import evaluate_live_answer


def _row(qid):
    rows = list(csv.DictReader(open(Path("datasets/v3.1/benchmark_queries_reviewed.csv"), encoding="utf-8-sig")))
    r = next(x for x in rows if x["query_id"] == qid)
    r["gold_passage_ids"] = [x.strip() for x in r.get("gold_passage_ids", "").split(",") if x.strip()]
    r["nearest_distractor_ids"] = [x.strip() for x in r.get("nearest_distractor_ids", "").split(",") if x.strip()]
    return r


def test_evaluate_live_answer_real_q010():
    row = _row("Q010")
    res = evaluate_live_answer("80% attendance is required.", row, ["KB07"])
    assert "stage" in res and "auto_pass" in res and "hit_any" in res


def test_evaluate_live_answer_real_q050():
    row = _row("Q050")
    res = evaluate_live_answer("The library fine is 10 rupees.", row, ["KB02"])
    assert res["stage"] in ("judge", "auto")
    assert res["hit_any"] is None or res["hit_any"] is False
