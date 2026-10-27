#!/usr/bin/env python
"""
Test MuRIL pooling respects padding by encoding short sentence alone vs in batch with longer sentence.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.embeddings import MuRIL, MURIL_MODEL
from pipeline.kb import build_collection
from pipeline.retrieve import retrieve
import chromadb

print("="*60)
print("MuRIL Pooling Test")
print("="*60)

# Load MuRIL
print(f"\nLoading MuRIL model: {MURIL_MODEL}")
muril = MuRIL()

# Test 1: Short sentence alone
short_sentence = "ಅಟೆಂಡೆನ್ಸ್ ಅವಶ್ಯಕತೆ ಏನು?"
print(f"\nShort sentence: {short_sentence}")
vec_short_alone = muril.query(short_sentence)
print(f"  Vector shape: {np.array(vec_short_alone).shape}")
print(f"  Vector norm: {np.linalg.norm(vec_short_alone):.6f}")

# Test 2: Same short sentence in batch with longer sentence
long_sentence = "ವಿದ್ಯಾರ್ಥಿಗಳು ಪ್ರತಿ ಕೋರ್ಸ್‌ನಲ್ಲಿ ಕನಿಷ್ಠ ಎಂಭತ್ತು ಪ್ರತಿಶತ ಹಾಜಾರನ್ನು ಕಡ್ಡಾಯವಾಗಿ ಕಾಪಾಡಬೇಕು ಮತ್ತು ಹಾಜಾರಿನ ಕೊರತೆಯಿದ್ದರೆ ಅವರನ್ನು ಪರೀಕ್ಷೆಗೆ ಅನುಮತಿಸಲಾಗುವುದಿಲ್ಲ ಅಥವಾ ಅವರ ಗ್ರೇಡ್‌ಗಳನ್ನು ಕಡಿಮೆ ಮಾಡಲಾಗುತ್ತದೆ."
print(f"\nLong sentence: {long_sentence}")
vec_batch = muril.docs([short_sentence, long_sentence])
vec_short_in_batch = vec_batch[0]
print(f"  Short sentence vector shape: {np.array(vec_short_in_batch).shape}")
print(f"  Short sentence vector norm: {np.linalg.norm(vec_short_in_batch):.6f}")

# Test 3: Cosine similarity
similarity = 1 - cosine(vec_short_alone, vec_short_in_batch)
print(f"\nCosine similarity (alone vs in batch): {similarity:.6f}")

if similarity > 0.999:
    print("  PASS: Similarity > 0.999, pooling respects padding")
else:
    print(f"  FAIL: Similarity {similarity} < 0.999, pooling may not respect padding")

# Test 4: Check Chroma collection metadata
print("\n" + "="*60)
print("Chroma Collection Metadata Check")
print("="*60)

try:
    col = build_collection("muril", force_rebuild=True)
    print(f"\nCollection: kb_muril")
    print(f"  Metadata: {col.metadata}")
    print(f"  Distance space: {col.metadata.get('hnsw:space', 'unknown')}")
    
    if col.metadata.get('hnsw:space') == 'cosine':
        print("  PASS: Chroma using cosine distance")
    else:
        print(f"  WARNING: Chroma using {col.metadata.get('hnsw:space')} distance")
except Exception as e:
    print(f"  ERROR: {e}")
    import traceback
    traceback.print_exc()

# Test 5: Retrieve with MuRIL
print("\n" + "="*60)
print("MuRIL Retrieval Test")
print("="*60)

import csv
queries_csv = Path(__file__).parent.parent / "queries" / "queries.csv"
dev_queries = []
with open(queries_csv, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row['split'] == 'dev' and row['language'] == 'en':
            dev_queries.append(row)
            if len(dev_queries) >= 3:
                break

print(f"\nRetrieving for {len(dev_queries)} dev queries with MuRIL...")
for q in dev_queries:
    query_id = q['query_id']
    query_text = q['query']
    gold_ids = [id.strip() for id in q['gold_passage_ids'].split(',') if id.strip()]
    
    results = retrieve(query_text, "muril", k=3)
    retrieved_ids = [r['id'] for r in results]
    
    if gold_ids:
        gold_hit = any(g in retrieved_ids for g in gold_ids)
        print(f"\n  Query {query_id}: {query_text[:50]}...")
        print(f"    Retrieved: {retrieved_ids}")
        print(f"    Gold IDs: {gold_ids}")
        print(f"    Gold in top-3: {gold_hit}")
    else:
        print(f"\n  Query {query_id}: {query_text[:50]}...")
        print(f"    Retrieved: {retrieved_ids}")
        print(f"    Gold IDs: n/a (no gold)")

print("\nMuRIL pooling test complete")
