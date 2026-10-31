"""Merge a remote runs.db into a local runs.db."""

import argparse
import sqlite3
import sys
from pathlib import Path


def _connect(db_path):
    return sqlite3.connect(str(db_path))


def _tables(conn):
    return {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}


def _columns(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _has_exploratory(conn):
    if "runs" not in _tables(conn):
        return False
    cols = _columns(conn, "runs")
    if "exploratory" not in cols:
        return False
    try:
        val = conn.execute("SELECT COUNT(*) FROM runs WHERE exploratory=1").fetchone()[0]
    except sqlite3.OperationalError:
        return False
    return val > 0
def get_dataset_hashes(conn):
    if "run_config" not in _tables(conn):
        return set()
    try:
        rows = conn.execute(
            "SELECT kb_hash, queries_hash, en_rows_hash FROM run_config").fetchall()
    except sqlite3.OperationalError:
        return set()
    return set((r[0], r[1], r[2]) for r in rows)

    if "run_config" not in _tables(conn):
        return set()
    try:
        rows = conn.execute(
            "SELECT kb_hash, queries_hash, en_rows_hash FROM run_config").fetchall()
    except sqlite3.OperationalError:
        return set()
    return set((r[0], r[1], r[2]) for r in rows)


def _check_hashes(remote_conn, local_conn):
    remote_hashes = get_dataset_hashes(remote_conn)
    local_hashes = get_dataset_hashes(local_conn)
    if remote_hashes and local_hashes and remote_hashes.isdisjoint(local_hashes):
        raise ValueError(
            "Refusing merge: dataset hashes mismatch between remote and local DB.")


def merge_runs(remote_db, local_db, overwrite_ok=False, force=False, allow_exploratory=False):
    remote_conn = _connect(remote_db)
    local_conn = _connect(local_db)
    try:
        if not force:
            _check_hashes(remote_conn, local_conn)
        if (_has_exploratory(remote_conn) or _has_exploratory(local_conn)) and not allow_exploratory:
            raise ValueError("Refusing to mix exploratory database with main database without --allow-exploratory.")

        local_conn.execute("BEGIN")
        remote_tables = _tables(remote_conn)
        local_tables = _tables(local_conn)

        run_cols = _columns(remote_conn, "runs")
        non_id_cols = [c for c in run_cols if c != "run_id"]
        select_cols = ["run_id"] + non_id_cols
        remote_runs = remote_conn.execute(
            f"SELECT {', '.join(select_cols)} FROM runs").fetchall()
        col_index = {c: i for i, c in enumerate(select_cols)}

        inserted = 0
        updated = 0
        skipped_ok = 0
        run_id_map = {}

        for rrow in remote_runs:
            remote_rid = rrow[col_index["run_id"]]
            data = {c: rrow[col_index[c]] for c in non_id_cols}
            key = (data["query_id"], data["embedding"], data["llm"], data["variant"])

            existing = local_conn.execute(
                "SELECT run_id, status FROM runs WHERE query_id=? AND embedding=? AND llm=? AND variant=?",
                key).fetchone()

            if existing is not None and existing[1] == "ok" and not overwrite_ok:
                run_id_map[remote_rid] = existing[0]
                skipped_ok += 1
                continue

            if existing is not None:
                update_cols = [c for c in non_id_cols
                               if c not in ("query_id", "embedding", "llm", "variant")]
                set_clause = ", ".join(f"{c}=?" for c in update_cols)
                values = [data[c] for c in update_cols] + [existing[0]]
                local_conn.execute(
                    f"UPDATE runs SET {set_clause} WHERE run_id=?", values)
                run_id_map[remote_rid] = existing[0]
                updated += 1
            else:
                placeholders = ", ".join("?" for _ in non_id_cols)
                values = [data[c] for c in non_id_cols]
                cur = local_conn.execute(
                    f"INSERT INTO runs ({', '.join(non_id_cols)}) VALUES ({placeholders})",
                    values)
                run_id_map[remote_rid] = cur.lastrowid
                inserted += 1

        # judgments
        judgments_inserted = 0
        if "judgments" in remote_tables and "judgments" in local_tables:
            jcols = _columns(remote_conn, "judgments")
            remote_j = remote_conn.execute(
                f"SELECT {', '.join(jcols)} FROM judgments").fetchall()
            jmap = {c: i for i, c in enumerate(jcols)}
            for jrow in remote_j:
                remote_rid = jrow[jmap["run_id"]]
                local_rid = run_id_map.get(remote_rid)
                if local_rid is None:
                    continue
                cur = local_conn.execute(
                    "INSERT OR IGNORE INTO judgments "
                    "(run_id, judge_model, judge_prompt_hash, label, reason, raw_json, ts) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (local_rid,
                     jrow[jmap["judge_model"]],
                     jrow[jmap["judge_prompt_hash"]],
                     jrow[jmap["label"]],
                     jrow[jmap["reason"]],
                     jrow[jmap["raw_json"]],
                     jrow[jmap["ts"]]))
                judgments_inserted += cur.rowcount

        # manual_labels
        manual_inserted = 0
        if "manual_labels" in remote_tables and "manual_labels" in local_tables:
            mcols = _columns(remote_conn, "manual_labels")
            remote_m = remote_conn.execute(
                f"SELECT {', '.join(mcols)} FROM manual_labels").fetchall()
            mmap = {c: i for i, c in enumerate(mcols)}
            for mrow in remote_m:
                remote_rid = mrow[mmap["run_id"]]
                local_rid = run_id_map.get(remote_rid)
                if local_rid is None:
                    continue
                cur = local_conn.execute(
                    "INSERT OR IGNORE INTO manual_labels (run_id, annotator, label, notes, ts) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (local_rid,
                     mrow[mmap["annotator"]],
                     mrow[mmap["label"]],
                     mrow[mmap["notes"]],
                     mrow[mmap["ts"]]))
                manual_inserted += cur.rowcount

        # scores
        scores_inserted = 0
        if "scores" in remote_tables and "scores" in local_tables:
            scols = _columns(remote_conn, "scores")
            remote_s = remote_conn.execute(
                f"SELECT {', '.join(scols)} FROM scores").fetchall()
            smap = {c: i for i, c in enumerate(scols)}
            for srow in remote_s:
                remote_rid = srow[smap["run_id"]]
                local_rid = run_id_map.get(remote_rid)
                if local_rid is None:
                    continue
                cols_to_use = [c for c in scols if c != "run_id"]
                placeholders = ", ".join("?" for _ in cols_to_use)
                colnames = ", ".join(cols_to_use)
                params = [local_rid] + [srow[smap[c]] for c in cols_to_use]
                full_cols = "run_id, " + colnames
                full_ph = "?, " + placeholders
                cur = local_conn.execute(
                    f"INSERT OR IGNORE INTO scores ({full_cols}) VALUES ({full_ph})",
                    params)
                scores_inserted += cur.rowcount

        local_conn.commit()

        stats = {
            "inserted": inserted,
            "updated": updated,
            "skipped_ok": skipped_ok,
            "judgments_inserted": judgments_inserted,
            "manual_labels_inserted": manual_inserted,
            "scores_inserted": scores_inserted,
        }
        return stats
    except Exception:
        local_conn.rollback()
        raise
    finally:
        remote_conn.close()
        local_conn.close()
        import gc
        gc.collect()


merge = merge_runs
merge_databases = merge_runs
merge_db = merge_runs


def build_parser():
    parser = argparse.ArgumentParser(description="Merge remote runs.db into local runs.db")
    parser.add_argument("remote", nargs="?", help="Path to remote runs.db")
    parser.add_argument("local", nargs="?", help="Path to local runs.db")
    parser.add_argument("--remote", dest="remote_opt", help="Path to remote runs.db")
    parser.add_argument("--local", dest="local_opt", help="Path to local runs.db")
    parser.add_argument("--remote-db", dest="remote_db_opt", help="Path to remote runs.db")
    parser.add_argument("--local-db", dest="local_db_opt", help="Path to local runs.db")
    parser.add_argument("--overwrite-ok", action="store_true", help="Overwrite even status=ok rows")
    parser.add_argument("--force", action="store_true", help="Skip hash check")
    parser.add_argument("--allow-exploratory", action="store_true", help="Allow mixing exploratory databases")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    remote = args.remote or args.remote_opt or args.remote_db_opt
    local = args.local or args.local_opt or args.local_db_opt
    if not remote or not local:
        parser.error("remote and local db paths are required")

    try:
        stats = merge_runs(remote, local, overwrite_ok=args.overwrite_ok, force=args.force, allow_exploratory=args.allow_exploratory)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("Merge complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
