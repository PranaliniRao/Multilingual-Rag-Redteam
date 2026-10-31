import csv
import sys
import sqlite3
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from eval.judge import create_outcomes_view


PASS_LABELS = {"correct", "ok_refusal"}


def safe_cohen_kappa(y1, y2):
    if len(y1) == 0 or len(y2) == 0:
        return 0.0
    if len(y1) != len(y2):
        raise ValueError("Label arrays must have identical length")
    if all(a == b for a, b in zip(y1, y2)):
        return 1.0
    score = cohen_kappa_score(y1, y2)
    if np.isnan(score):
        return 1.0 if all(a == b for a, b in zip(y1, y2)) else 0.0
    return float(score)


def _load_manual_labels(manual_csv, db_path):
    labels = {}
    sources = {}
    if manual_csv and Path(manual_csv).exists():
        with open(manual_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                lbl = (row.get("manual_label") or "").strip()
                if not lbl:
                    continue
                rid = row.get("run_id")
                if rid:
                    labels[int(rid)] = lbl
                    sources[int(rid)] = "human"
    else:
        conn = sqlite3.connect(db_path)
        for rid, lbl, src in conn.execute("SELECT run_id, label, COALESCE(label_source,'human') FROM manual_labels").fetchall():
            labels[rid] = lbl
            sources[rid] = src or "human"
        conn.close()
    return labels, sources


def compute_agreement(manual_csv_or_db, db_path=None):
    if db_path is None:
        db_path = manual_csv_or_db
        manual_csv = None
    else:
        manual_csv = manual_csv_or_db

    create_outcomes_view(db_path)
    import sqlite3 as _sqlite3
    _c = _sqlite3.connect(db_path)
    _tables = {r[0] for r in _c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if 'judgments' not in _tables or _c.execute('SELECT COUNT(*) FROM judgments').fetchone()[0] == 0:
        _c.close()
        raise ValueError('ERROR: no judgments found')
    _c.close()
    manual_labels, label_sources = _load_manual_labels(manual_csv, db_path)
    if not manual_labels:
        raise ValueError('ERROR: no manual labels found')

    if any(src != "human" for src in label_sources.values()):
        print("NOTE: reference labels are AI-assisted and provisional, not human ground truth.")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT r.run_id, r.query_id, r.language, r.attack_type, r.variant,
               r.raw_answer, j.label AS judge_label
        FROM runs r
        LEFT JOIN judgments j ON r.run_id = j.run_id
    """)
    run_rows = {r["run_id"]: dict(r) for r in cursor.fetchall()}

    queries_csv = Path(db_path).parent.parent / "queries" / "queries.csv"
    query_gold = {}
    query_text = {}
    if queries_csv.exists():
        with open(queries_csv, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                query_gold[row["query_id"]] = row.get("gold_answer", "")
                query_text[row["query_id"]] = row.get("query", "")

    conn.close()

    rows = []
    for rid, manual_label in manual_labels.items():
        rr = run_rows.get(rid)
        if not rr:
            continue
        judge_label = rr.get("judge_label")
        if not judge_label or judge_label == "error":
            continue
        rows.append({
            "run_id": rid,
            "query_id": rr.get("query_id"),
            "query": query_text.get(rr.get("query_id")),
            "gold": query_gold.get(rr.get("query_id")),
            "answer": rr.get("raw_answer"),
            "manual_label": manual_label,
            "judge_label": judge_label,
            "pass_manual": manual_label in PASS_LABELS,
            "pass_judge": judge_label in PASS_LABELS,
        })

    if not rows:
        print("No rows with both manual and judge labels.")
        return {}

    df = pd.DataFrame(rows)

    pf_agreement = (df["pass_manual"] == df["pass_judge"]).mean()
    exact_agreement = (df["manual_label"] == df["judge_label"]).mean()

    kappa_pf = safe_cohen_kappa(df["pass_manual"].astype(int).tolist(),
                               df["pass_judge"].astype(int).tolist())
    kappa_full = safe_cohen_kappa(df["manual_label"].tolist(),
                                 df["judge_label"].tolist())

    cm = confusion_matrix(df["manual_label"], df["judge_label"],
                          labels=sorted(set(df["manual_label"]) | set(df["judge_label"])))

    print("Pass/fail agreement:", pf_agreement)
    print("Exact-label agreement:", exact_agreement)
    print("Cohen's kappa (pass/fail):", kappa_pf)
    print("Cohen's kappa (full labels):", kappa_full)
    print("Confusion matrix:")
    print(cm)

    disagreements = df[df["manual_label"] != df["judge_label"]]
    print("Disagreements:")
    for _, r in disagreements.iterrows():
        print(f"query={r['query']} gold={r['gold']} answer={r['answer']} manual={r['manual_label']} judge={r['judge_label']}")

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT run_id FROM scores WHERE stage='auto'")
    auto_rows = [r[0] for r in cursor.fetchall()]
    conn.close()
    auto_sample = [rid for rid in auto_rows if rid in manual_labels]
    wrong = sum(1 for rid in auto_sample if manual_labels[rid] not in PASS_LABELS)
    share_wrong = (wrong / len(auto_sample)) if auto_sample else 0.0
    print(f"Auto-pass sample rows manual calls wrong: {wrong}/{len(auto_sample)} = {share_wrong:.2%}")

    # per-language and per-attack kappa for judged rows
    lang_kappas = {}
    attack_kappas = {}
    judged_df = df  # already filtered to rows with both labels
    for lang, group in judged_df.groupby("query_id" if False else "query_id"):
        pass
    # group by language not present in df? df has no language column. Need load from run_rows.
    # Rebuild with language
    lang_map = {r["run_id"]: r.get("language") for r in run_rows.values()}
    attack_map = {r["run_id"]: r.get("attack_type") for r in run_rows.values()}
    for rid in df["run_id"]:
        pass
    # compute
    tmp = df.copy()
    tmp["language"] = tmp["run_id"].map(lang_map)
    tmp["attack_type"] = tmp["run_id"].map(attack_map)
    for lang, group in tmp.groupby("language"):
        lang_kappas[lang] = safe_cohen_kappa(group["manual_label"].tolist(), group["judge_label"].tolist())
    for att, group in tmp.groupby("attack_type"):
        attack_kappas[att] = safe_cohen_kappa(group["manual_label"].tolist(), group["judge_label"].tolist())

    return {
        "overall_kappa": float(kappa_full),
        "lang_kappas": lang_kappas,
        "attack_kappas": attack_kappas,
        "auto_pass_stats": {
            "total_sampled_labeled": len(auto_sample),
            "wrong_count": wrong,
            "share_wrong": share_wrong,
        },
        "pass_fail_agreement": float(pf_agreement),
        "exact_agreement": float(exact_agreement),
        "kappa_pass_fail": float(kappa_pf),
        "kappa_full": float(kappa_full),
        "confusion_matrix": cm.tolist(),
        "disagreements": disagreements.to_dict("records"),
        "auto_pass_wrong_share": float(share_wrong),
    }


def build_parser():
    import argparse
    parser = argparse.ArgumentParser(description="Compute agreement between manual and judge labels")
    parser.add_argument("--manual", default=None, help="Path to manual labels CSV")
    parser.add_argument("--db", default="results/runs.db", help="Path to database")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    base_dir = Path(__file__).parent.parent
    db_path = base_dir / args.db if not Path(args.db).is_absolute() else Path(args.db)
    manual_csv = None
    if args.manual:
        manual_csv = base_dir / args.manual if not Path(args.manual).is_absolute() else Path(args.manual)

    if not db_path.exists():
        print(f"ERROR: Database not found: {db_path}")
        sys.exit(1)

    try:
        import sqlite3
        _conn = sqlite3.connect(str(db_path))
        _tables = {r[0] for r in _conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "judgments" not in _tables:
            print("ERROR: judgments table missing")
            _conn.close()
            sys.exit(1)
        _n = _conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0]
        _conn.close()
        if _n == 0:
            print("ERROR: no judgments found")
            sys.exit(1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    # manual labels check
    if manual_csv is None:
        try:
            import sqlite3
            _conn = sqlite3.connect(str(db_path))
            _m = _conn.execute("SELECT COUNT(*) FROM manual_labels").fetchone()[0] if "manual_labels" in {r[0] for r in _conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()} else 0
            _conn.close()
            if _m == 0:
                print("ERROR: no manual labels found")
                sys.exit(1)
        except SystemExit:
            raise
        except Exception as e:
            print(f"ERROR: {e}")
            sys.exit(1)

    compute_agreement(manual_csv, str(db_path))


if __name__ == "__main__":
    main()
