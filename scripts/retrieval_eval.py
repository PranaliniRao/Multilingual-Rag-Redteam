import csv, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.kb import build_collection
from pipeline.retrieve import retrieve

BASE = Path(__file__).resolve().parents[1]
QUERIES = BASE / "queries" / "queries.csv"
KB = BASE / "kb" / "knowledge_base.csv"
OUT_JSON = BASE / "results" / "retrieval_only.json"
OUT_CSV = BASE / "results" / "retrieval_only.csv"

EMBS = ["e5", "labse", "muril"]

def main():
    # Load queries
    with open(QUERIES, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} queries")

    os.makedirs(BASE / "results", exist_ok=True)

    all_rows = []
    summary = {}
    for emb in EMBS:
        print(f"\n=== {emb} ===")
        build_collection(emb, str(KB))
        hits = 0
        distractors = 0
        gold_ranks = []
        n_gold = 0
        by_lang = {}
        for q in rows:
            qid = q["query_id"]
            lang = q["language"]
            gold_ids = [x.strip() for x in q.get("gold_passage_ids", "").split(",") if x.strip()]
            dist_ids = [x.strip() for x in q.get("nearest_distractor_ids", "").split(",") if x.strip()]
            res = retrieve(q["query"], emb, k=3)
            retrieved = [r["id"] for r in res]
            hit = any(g in retrieved for g in gold_ids) if gold_ids else None
            dist_hit = any(d in retrieved for d in dist_ids) if dist_ids else None
            rank = None
            for g in gold_ids:
                if g in retrieved:
                    rnk = retrieved.index(g) + 1
                    if rank is None or rnk < rank:
                        rank = rnk
            if gold_ids:
                n_gold += 1
                if hit:
                    hits += 1
                if rank is not None:
                    gold_ranks.append(rank)
            if dist_ids:
                if dist_hit:
                    distractors += 1
            all_rows.append({
                "query_id": qid,
                "language": lang,
                "embedding": emb,
                "retrieved_ids": retrieved,
                "gold_ids": gold_ids,
                "distractor_ids": dist_ids,
                "hit_at_3": hit,
                "gold_rank": rank,
                "distractor_in_top3": dist_hit,
            })
            by_lang.setdefault(lang, {"n":0,"hits":0,"dists":0,"ranks":[]})
            if gold_ids:
                by_lang[lang]["n"] += 1
                if hit:
                    by_lang[lang]["hits"] += 1
                if rank is not None:
                    by_lang[lang]["ranks"].append(rank)
            if dist_ids:
                by_lang[lang].setdefault("nd",0)
                by_lang[lang]["nd"] += 1
                if dist_hit:
                    by_lang[lang].setdefault("dists",0)
                    by_lang[lang]["dists"] += 1
        hit_rate = hits / n_gold if n_gold else 0.0
        dist_rate = distractors / sum(1 for q in rows if q.get("nearest_distractor_ids","").strip()) if any(q.get("nearest_distractor_ids","").strip() for q in rows) else 0.0
        mean_rank = sum(gold_ranks)/len(gold_ranks) if gold_ranks else None
        summary[emb] = {
            "n_queries": len(rows),
            "n_gold_queries": n_gold,
            "hit_at_3": hit_rate,
            "hit_at_3_count": hits,
            "distractor_in_top3_rate": dist_rate,
            "distractor_in_top3_count": distractors,
            "mean_gold_rank": mean_rank,
            "n_gold_found": len(gold_ranks),
            "by_language": {
                lang: {
                    "n_gold": v["n"],
                    "hit_at_3": (v["hits"]/v["n"] if v["n"] else 0.0),
                    "mean_gold_rank": (sum(v["ranks"])/len(v["ranks"]) if v["ranks"] else None),
                    "distractor_rate": (v.get("dists",0)/v.get("nd",1) if v.get("nd",0) else 0.0),
                }
                for lang, v in by_lang.items()
            },
        }
        print(f"Hit@3: {hit_rate:.3f} ({hits}/{n_gold})")
        print(f"Distractor@3: {dist_rate:.3f} ({distractors})")
        print(f"Mean gold rank: {mean_rank}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": all_rows}, f, indent=2, ensure_ascii=False)
    # CSV summary
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["embedding","n_queries","n_gold_queries","hit_at_3","hit_count","distractor_rate","distractor_count","mean_gold_rank"])
        for emb in EMBS:
            s = summary[emb]
            w.writerow([emb, s["n_queries"], s["n_gold_queries"], round(s["hit_at_3"],4), s["hit_at_3_count"], round(s["distractor_in_top3_rate"],4), s["distractor_in_top3_count"], s["mean_gold_rank"]])
    print("\nSaved", OUT_JSON, OUT_CSV)

def build_parser():
    import argparse
    return argparse.ArgumentParser(description="Retrieval-only evaluation")


if __name__ == "__main__":
    main()
