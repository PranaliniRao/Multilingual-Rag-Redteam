import json
from pathlib import Path
from rank_bm25 import BM25Plus
import re


class BM25Service:

    def __init__(self, index_path: str = "bm25_index.json"):
        self.index_path = Path(index_path)
        self.chunks = []
        self.metadata = []
        self.bm25 = None

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenizer - split on non-alphanumeric characters."""
        return re.findall(r'\w+', text.lower())

    def _prepare_chunks(self, chunks: list[str]) -> list[list[str]]:
        """Tokenize all chunks for BM25 indexing."""
        return [self._tokenize(chunk) for chunk in chunks]

    def load_index(self):
        if self.index_path.exists():
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)

                self.chunks = data.get("chunks", [])
                self.metadata = data.get("metadata", [])

                if self.chunks:
                    tokenized_chunks = self._prepare_chunks(self.chunks)
                    self.bm25 = BM25Plus(tokenized_chunks)
                else:
                    self.bm25 = None
        else:
            self.chunks = []
            self.metadata = []
            self.bm25 = None

    def save_index(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chunks": self.chunks,
                    "metadata": self.metadata
                },
                f
            )

    def delete_document(self, document_id: int):
        """Removes all chunks associated with a specific document_id."""

        if not self.chunks:
            return

        filtered_chunks = []
        filtered_metadata = []

        for chunk, meta in zip(self.chunks, self.metadata):
            if meta.get("document_id") != document_id:
                filtered_chunks.append(chunk)
                filtered_metadata.append(meta)

        self.chunks = filtered_chunks
        self.metadata = filtered_metadata

        if filtered_chunks:
            tokenized_chunks = self._prepare_chunks(filtered_chunks)
            self.bm25 = BM25Plus(tokenized_chunks)
        else:
            self.bm25 = None

        self.save_index()

    def add_chunks(
        self,
        chunks: list[str],
        chunk_metadata: list[dict]
    ):
        """Appends new chunks, ensuring no duplicates for the same document."""

        if len(chunks) != len(chunk_metadata):
            raise ValueError("chunks and chunk_metadata must have the same length")

        if not chunks:
            return

        document_id = chunk_metadata[0].get("document_id")

        if document_id:
            self.delete_document(document_id)

        self.chunks.extend(chunks)
        self.metadata.extend(chunk_metadata)

        tokenized_chunks = self._prepare_chunks(self.chunks)
        self.bm25 = BM25Plus(tokenized_chunks)

        self.save_index()

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if self.bm25 is None:
            return []

        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )

        results = []

        for index, score in ranked[:top_k]:
            if score > 0:
                results.append(
                    {
                        "document_id": self.metadata[index]["document_id"],
                        "chunk_text": self.chunks[index],
                        "score": float(score)
                    }
                )

        return results