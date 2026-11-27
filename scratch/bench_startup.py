"""Diagnostic to find any slow line in live.render."""
import time
import os
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parents[1])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

t0 = time.time()
from app import data
print(f"data imported in {time.time()-t0:.2f}s")

t0 = time.time()
from app import live_engine
print(f"live_engine imported in {time.time()-t0:.2f}s")

t0 = time.time()
s = live_engine.get_collection_status()
print(f"get_collection_status in {time.time()-t0:.2f}s:", s)

t0 = time.time()
q = data.load_queries()
print(f"load_queries in {time.time()-t0:.2f}s: {len(q)} rows")
