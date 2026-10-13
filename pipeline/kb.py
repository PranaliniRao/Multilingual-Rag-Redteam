import csv
import chromadb
from .embeddings import EMBEDDERS

CHROMA_DIR = "chroma_db"


def build_collection(emb_name, passages_csv="kb/passages.csv"):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    name = f"kb_{emb_name}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    with open(passages_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    emb = EMBEDDERS[emb_name]()
    texts = [r["text"] for r in rows]
    col.add(ids=[r["passage_id"] for r in rows],
            documents=texts,
            embeddings=emb.docs(texts))
    return col
