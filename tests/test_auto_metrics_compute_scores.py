import shutil
from pathlib import Path

from eval.auto_metrics import compute_scores


def test_compute_scores_no_mock(tmp_path):
    db_src = Path("tests/fixtures/auto_metrics.db")
    q_src = Path("tests/fixtures/auto_metrics_queries.csv")
    db = tmp_path / "auto_metrics.db"
    shutil.copy(db_src, db)
    # copy wal/shm if present
    for suf in ("-wal", "-shm"):
        p = Path(str(db_src) + suf)
        if p.exists():
            shutil.copy(p, str(db) + suf)

    intent_routing, lang_routing = compute_scores(str(db), str(q_src))

    import sqlite3
    conn = sqlite3.connect(str(db))
    rows = conn.execute("SELECT answer_language FROM scores").fetchall()
    conn.close()
    langs = {r[0] for r in rows}
    assert "Latin" in langs
    assert "Devanagari" in langs
    assert "Kannada" in langs
    assert "mixed" in langs
    assert len(rows) == 4
