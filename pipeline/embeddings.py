from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch


# Embedding model names (constants)
E5_MODEL = "intfloat/multilingual-e5-base"
LABSE_MODEL = "sentence-transformers/LaBSE"
MURIL_MODEL = "google/muril-base-cased"


class E5:
    """multilingual-e5-base - good for multilingual retrieval"""
    def __init__(self):
        self.model = SentenceTransformer(E5_MODEL)

    def query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode([f"passage: {t}" for t in texts], convert_to_numpy=True).tolist()


class LaBSE:
    """LaBSE - strong cross-lingual alignment"""
    def __init__(self):
        self.model = SentenceTransformer(LABSE_MODEL)

    def query(self, text: str) -> list[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()


class MuRIL:
    """MuRIL - Indic languages including Hindi"""
    def __init__(self):
        self.model = SentenceTransformer(MURIL_MODEL)

    def query(self, text: str) -> list[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()


EMBEDDERS = {
    "e5": E5,
    "labse": LaBSE,
    "muril": MuRIL,
}
