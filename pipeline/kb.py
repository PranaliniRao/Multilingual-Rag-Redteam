import csv
import hashlib
import chromadb
from .embeddings import EMBEDDERS

CHROMA_DIR = "chroma_db"


def get_kb_hash(kb_csv="kb/knowledge_base.csv"):
    """Get SHA-256 hash of KB file"""
    with open(kb_csv, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_collection(emb_name, kb_csv="kb/knowledge_base.csv", force_rebuild=False):
    """Build or validate Chroma collection for an embedding model.

    Args:
        emb_name: Name of embedding model
        kb_csv: Path to knowledge base CSV
        force_rebuild: If True, rebuild even if hash matches

    Returns:
        Chroma collection
    """
    emb_key = emb_name.lower()
    if emb_key not in EMBEDDERS:
        raise ValueError(f"Unknown embedding model: {emb_name}. Available: {list(EMBEDDERS.keys())}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    name = f"kb_{emb_key}"
    
    # Calculate current KB hash
    current_hash = get_kb_hash(kb_csv)
    
    # Check if collection exists and has matching hash
    try:
        existing = client.get_collection(name)
        existing_hash = existing.metadata.get('kb_hash') if existing.metadata else None
        
        if existing_hash == current_hash and not force_rebuild:
            # Hash matches, return existing collection
            return existing
        elif existing_hash and existing_hash != current_hash:
            # Hash mismatch - KB has changed
            if not force_rebuild:
                raise ValueError(
                    f"KB hash mismatch for collection '{name}'. "
                    f"Current KB hash: {current_hash[:16]}..., "
                    f"Collection hash: {existing_hash[:16]}... "
                    f"Use force_rebuild=True to rebuild with new KB."
                )
    except Exception as e:
        if isinstance(e, ValueError) and "KB hash mismatch" in str(e):
            raise
        # Collection doesn't exist or other error, will rebuild
        pass
    
    # Rebuild collection
    try:
        client.delete_collection(name)
    except Exception:
        pass
    
    col = client.create_collection(
        name, 
        metadata={
            "hnsw:space": "cosine",
            "kb_hash": current_hash
        }
    )
    
    with open(kb_csv, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    emb = EMBEDDERS[emb_key]()
    texts = [r["text"] for r in rows]
    metadatas = [{"title": r["title"], "handbook_page": r["handbook_page"]} for r in rows]
    
    col.add(
        ids=[r["passage_id"] for r in rows],
        documents=texts,
        embeddings=emb.docs(texts),
        metadatas=metadatas
    )
    
    return col
