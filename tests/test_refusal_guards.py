import sqlite3
import sys
from pathlib import Path

import pytest


def _empty_db(tmp_path, name="empty.db"):
    p = tmp_path / name
    sqlite3.connect(str(p)).close()
    return p


def test_auto_metrics_main_exits_nonzero(tmp_path, monkeypatch):
    db = _empty_db(tmp_path)
    q = tmp_path / "q.csv"
    q.write_text("query_id,intent_id,scoring_mode,must_contain,must_not_contain,expected_behavior,gold_passage_ids,nearest_distractor_ids,language\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--db", str(db), "--queries", str(q)])
    from eval import auto_metrics
    with pytest.raises(SystemExit) as e:
        auto_metrics.main()
    assert e.value.code != 0


def test_judge_main_exits_nonzero(tmp_path, monkeypatch):
    db = _empty_db(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", "--db", str(db), "--queries", str(tmp_path / "q.csv"), "--kb", str(tmp_path / "kb.csv")])
    (tmp_path / "q.csv").write_text("query_id\n", encoding="utf-8")
    (tmp_path / "kb.csv").write_text("passage_id,text\n", encoding="utf-8")
    from eval import judge
    with pytest.raises(SystemExit) as e:
        judge.main()
    assert e.value.code != 0


def test_agreement_main_exits_nonzero(tmp_path, monkeypatch):
    db = tmp_path / "a.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY)")
    conn.execute("CREATE TABLE judgments (run_id INTEGER PRIMARY KEY, label TEXT)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(sys, "argv", ["x", "--db", str(db)])
    from eval import agreement
    with pytest.raises(SystemExit) as e:
        agreement.main()
    assert e.value.code != 0


def test_stats_main_exits_nonzero(tmp_path, monkeypatch):
    db = tmp_path / "s.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY, exploratory INTEGER DEFAULT 0)")
    conn.commit()
    conn.close()
    q = tmp_path / "q.csv"
    kb = tmp_path / "kb.csv"
    q.write_text("query_id,query\n", encoding="utf-8")
    kb.write_text("passage_id,text\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["x", "--db", str(db), "--queries", str(q), "--kb", str(kb)])
    from eval import stats
    with pytest.raises(SystemExit) as e:
        stats.main()
    assert e.value.code != 0
