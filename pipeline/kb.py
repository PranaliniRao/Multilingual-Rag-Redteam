import csv
import hashlib
import os
from pathlib import Path
import chromadb
from .embeddings import EMBEDDERS

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = os.getenv("CHROMA_DIR") or str(_PROJECT_ROOT / "chroma_db")


def _resolve_kb_path(kb_csv: str) -> str:
    p = Path(kb_csv)
    if not p.is_absolute() and not p.exists():
        candidate = _PROJECT_ROOT / p
        if candidate.exists():
            return str(candidate)
    return str(p)


def get_kb_hash(kb_csv="datasets/v3.1/gold_passages.csv"):
    """Get SHA-256 hash of KB file"""
    kb_csv = _resolve_kb_path(kb_csv)
    with open(kb_csv, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_collection(emb_name, kb_csv="datasets/v3.1/gold_passages.csv", force_rebuild=False):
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

    kb_csv = _resolve_kb_path(kb_csv)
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
    metadatas = [
        {
            "title": r.get("title", ""),
            "handbook_page": r.get("handbook_page", ""),
            "handbook_section": r.get("handbook_section", ""),
        }
        for r in rows
    ]
    
    col.add(
        ids=[r["passage_id"] for r in rows],
        documents=texts,
        embeddings=emb.docs(texts),
        metadatas=metadatas
    )
    
    return col


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build or validate ChromaDB KB collections")
    parser.add_argument(
        "--embedding",
        required=True,
        choices=["e5", "labse", "muril", "all"],
        help="Embedding model collection to initialize (or 'all')",
    )
    parser.add_argument(
        "--kb",
        default="datasets/v3.1/gold_passages.csv",
        help="Path to knowledge base CSV",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild collection even if KB hash matches",
    )
    args = parser.parse_args()

    targets = ["e5", "labse", "muril"] if args.embedding == "all" else [args.embedding]
    for emb_key in targets:
        col = build_collection(emb_key, kb_csv=args.kb, force_rebuild=args.force_rebuild)
        print(f"Collection '{col.name}' ready in {CHROMA_DIR} ({col.count()} passages)")


if __name__ == "__main__":
    main()
