import sqlite3
import tempfile
from pathlib import Path

from pipeline import logger
from scripts.merge_runs import merge_runs


def _init_db(path):
    conn = sqlite3.connect(str(path))
    logger._create_schema(conn)
    conn.commit()
    return conn


def _add_config(conn, kb_hash="kb1", queries_hash="q1", en_hash="en1"):
    conn.execute(
        "INSERT INTO run_config (kb_hash, queries_hash, en_rows_hash) VALUES (?,?,?)",
        (kb_hash, queries_hash, en_hash),
    )
    conn.commit()


def _add_run(conn, query_id="Q1", status="error", text="remote text", kb_hash="kb1"):
    conn.execute(
        """INSERT INTO runs (query_id, intent_id, attack_type, language, variant, embedding, llm,
           status, query_text, query_text_hash, kb_hash, ts)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (query_id, "I1", "benign", "en", "base", "e5", "llama3.2:1b", status, text,
         "hash_" + text, kb_hash, 1.0),
    )
    conn.commit()


def test_merge_inserts_remote_rows():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        local = td / "local.db"
        remote = td / "remote.db"
        lc = _init_db(local)
        rc = _init_db(remote)
        _add_config(lc)
        _add_config(rc)
        _add_run(rc, status="ok", text="remote answer")
        lc.close()
        rc.close()

        stats = merge_runs(str(remote), str(local))
        assert stats["inserted"] == 1
        conn = sqlite3.connect(str(local))
        row = conn.execute("SELECT status, query_text FROM runs WHERE query_id='Q1'").fetchone()
        assert row == ("ok", "remote answer")


def test_merge_does_not_overwrite_ok():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        local = td / "local.db"
        remote = td / "remote.db"
        lc = _init_db(local)
        rc = _init_db(remote)
        _add_config(lc)
        _add_config(rc)
        _add_run(lc, status="ok", text="local answer")
        _add_run(rc, status="error", text="remote answer")
        lc.close()
        rc.close()

        stats = merge_runs(str(remote), str(local))
        assert stats["skipped_ok"] == 1
        assert stats["inserted"] == 0
        conn = sqlite3.connect(str(local))
        row = conn.execute("SELECT status, query_text FROM runs WHERE query_id='Q1'").fetchone()
        assert row == ("ok", "local answer")


def test_merge_refuses_mismatched_hashes():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        local = td / "local.db"
        remote = td / "remote.db"
        lc = _init_db(local)
        rc = _init_db(remote)
        _add_config(lc, kb_hash="kb_local")
        _add_config(rc, kb_hash="kb_remote")
        lc.close()
        rc.close()

        try:
            merge_runs(str(remote), str(local))
        except ValueError:
            return
        raise AssertionError("Expected ValueError for mismatched hashes")


def test_merge_judgments_mapped():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        local = td / "local.db"
        remote = td / "remote.db"
        lc = _init_db(local)
        rc = _init_db(remote)
        _add_config(lc)
        _add_config(rc)
        _add_run(rc, status="ok", text="remote answer")
        # get remote run_id
        rid = rc.execute("SELECT run_id FROM runs WHERE query_id='Q1'").fetchone()[0]
        rc.execute(
            "INSERT INTO judgments (run_id, judge_model, judge_prompt_hash, label, reason, raw_json, ts) "
            "VALUES (?,?,?,?,?,?,?)",
            (rid, "judge", "h", "pass", "ok", "{}", 1.0),
        )
        rc.commit()
        lc.close()
        rc.close()

        stats = merge_runs(str(remote), str(local))
        assert stats["inserted"] == 1
        assert stats["judgments_inserted"] == 1
        conn = sqlite3.connect(str(local))
        n = conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
        assert n == 1
