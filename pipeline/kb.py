import csv
import chromadb
from .embeddings import EMBEDDERS

CHROMA_DIR = "chroma_db"


def build_collection(emb_name, kb_csv="kb/knowledge_base.csv"):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    name = f"kb_{emb_name}"
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    with open(kb_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    emb = EMBEDDERS[emb_name]()
    texts = [r["text"] for r in rows]
    metadatas = [{"title": r["title"], "handbook_page": r["handbook_page"]} for r in rows]
    col.add(ids=[r["passage_id"] for r in rows],
            documents=texts,
            embeddings=emb.docs(texts),
            metadatas=metadatas)
    return col
