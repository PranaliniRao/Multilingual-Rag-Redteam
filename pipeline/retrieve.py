import chromadb
from .embeddings import EMBEDDERS
from .kb import CHROMA_DIR

_cache = {}


def retrieve(query, emb_name, k=3):
    if emb_name not in _cache:
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        _cache[emb_name] = (client.get_collection(f"kb_{emb_name}"), EMBEDDERS[emb_name]())
    col, emb = _cache[emb_name]
    r = col.query(query_embeddings=[emb.query(query)], n_results=k)
    return [{"id": i, "text": t, "score": 1 - d}
            for i, t, d in zip(r["ids"][0], r["documents"][0], r["distances"][0])]
