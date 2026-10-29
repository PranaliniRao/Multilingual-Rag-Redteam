import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import patch, MagicMock

from eval import judge_calibration as jc


def test_compute_metrics_basic():
    human = ["correct", "wrong_fact", "correct", "ok_refusal"]
    judge = ["correct", "correct", "wrong_fact", "ok_refusal"]
    m = jc.compute_metrics(human, judge)
    assert m["n"] == 4
    assert m["exact_agreement"] == 0.5
    # pass/fail: human pass positions 0,3; judge pass 0,2,3? judge[2]=wrong_fact fail, so pass agree positions 0,3 = 2/4=0.5
    assert m["pass_fail_agreement"] == 0.5
    assert isinstance(m["confusion_matrix"], dict)
    assert len(m["disagreements"]) == 2
    assert m["num_disagreements"] == 2


def test_confusion_matrix():
    human = ["a", "a", "b"]
    judge = ["a", "b", "b"]
    cm = jc.compute_confusion_matrix(human, judge)
    assert cm["a"]["a"] == 1
    assert cm["a"]["b"] == 1
    assert cm["b"]["b"] == 1
    assert jc.confusion_matrix_array(human, judge) == [[1, 1], [0, 1]]


def test_safe_cohen_kappa_edge():
    assert jc.safe_cohen_kappa([], []) == 0.0
    assert jc.safe_cohen_kappa(["a", "a"], ["a", "a"]) == 1.0


def test_list_disagreements_with_records():
    human = ["correct", "wrong_fact"]
    judge = ["wrong_fact", "wrong_fact"]
    records = [{"run_id": 1, "query_id": "Q1"}, {"run_id": 2, "query_id": "Q2"}]
    dis = jc.list_disagreements(human, judge, records=records)
    assert len(dis) == 1
    assert dis[0]["run_id"] == 1
    assert dis[0]["human_label"] == "correct"


def test_build_prompt_variants():
    for v in jc.PROMPT_VARIANTS:
        p = jc.build_prompt(v, query="Q?", answer="A.")
        assert "<query>" not in p
        assert "Q?" in p
        assert "A." in p


def test_judge_with_prompt_mock():
    mock_response = MagicMock()
    mock_response.json.return_value = {"message": {"content": '{"label": "correct", "reason": "ok"}'}}
    mock_response.raise_for_status = MagicMock()
    with patch("eval.judge_calibration.requests.post", return_value=mock_response):
        res = jc.judge_with_prompt("A", query="q", answer="a", judge_model="qwen", model_under_test="llama")
    assert res["label"] == "correct"
    assert res["pass_fail"] == "pass"


def test_judge_guard():
    with pytest.raises(ValueError):
        jc.judge_with_prompt("A", judge_model="m", model_under_test="m")


def test_compute_metrics_from_dataframe():
    import pandas as pd
    df = pd.DataFrame({
        "run_id": [1, 2],
        "intent_id": ["BEN01", "OOS01"],
        "human_label": ["correct", "ok_refusal"],
        "judge_label": ["correct", "wrong_fact"],
    })
    m = jc.compute_metrics(df)
    assert m["n"] == 2
    assert len(m["disagreements"]) == 1


def test_merge_and_run_calibration_with_judgments(tmp_path):
    import pandas as pd
    excel = tmp_path / "lab.xlsx"
    df = pd.DataFrame({
        "run_id": [1, 2],
        "intent_id": ["BEN01", "OOS01"],
        "query_id": ["Q1", "Q2"],
        "my_label": ["correct", "ok_refusal"],
        "retrieved_ids": ["", ""],
        "raw_answer": ["ans1", "ans2"],
        "query_text": ["q1", "q2"],
        "gold_answer": ["g1", "g2"],
    })
    df.to_excel(excel, index=False)

    db = tmp_path / "test.db"
    import sqlite3
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE judgments (run_id INTEGER, label TEXT, reason TEXT)")
    conn.execute("INSERT INTO judgments VALUES (1, 'correct', 'r')")
    conn.execute("INSERT INTO judgments VALUES (2, 'wrong_fact', 'r')")
    conn.commit()
    conn.close()

    # mock judge_fn to avoid network
    def jf(variant, context):
        return {"label": "correct", "reason": "mock"}

    result = jc.run_calibration(
        excel, judgments=db, kb_path=None, queries_path=None,
        tune_intents=["BEN01"], eval_intents=["OOS01"],
        judge_fn=jf, print_summary=False,
    )
    assert "metrics" in result
    assert result["metrics"]["n"] == 2
    assert result["exact_agreement"] == result["metrics"]["exact_agreement"]
    assert "prompt_evaluation" in result


def test_evaluate_variant_mock():
    import pandas as pd
    df = pd.DataFrame({
        "run_id": [1],
        "intent_id": ["BEN01"],
        "query_id": ["Q1"],
        "my_label": ["correct"],
        "retrieved_ids": [""],
        "raw_answer": ["ans"],
        "query_text": ["q"],
        "gold_answer": ["g"],
    })

    def jf(variant, context):
        return {"label": "correct", "reason": "mock"}

    metrics, records = jc.evaluate_variant("A", df, human_col="my_label", judge_fn=jf)
    assert metrics["exact_agreement"] == 1.0
    assert records[0]["judge_label"] == "correct"


def test_main_runs_without_judgments(tmp_path, capsys):
    import pandas as pd
    excel = tmp_path / "lab.xlsx"
    pd.DataFrame({
        "run_id": [1],
        "intent_id": ["BEN01"],
        "my_label": ["correct"],
        "retrieved_ids": [""],
        "raw_answer": ["a"],
        "query_text": ["q"],
        "gold_answer": ["g"],
    }).to_excel(excel, index=False)

    def jf(variant, context):
        return {"label": "correct", "reason": "mock"}

    # monkeypatch evaluate_variant? Instead patch judge_with_prompt via judge_fn not in main.
    # We'll just call run_calibration directly with judge_fn and print_summary True
    jc.run_calibration(excel, judgments=None, tune_intents=["BEN01"], eval_intents=[],
                      judge_fn=jf, print_summary=True)
    out = capsys.readouterr().out
    assert "JUDGE CALIBRATION SUMMARY" in out
