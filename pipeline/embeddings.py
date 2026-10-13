from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import torch


class E5:
    """multilingual-e5-base - good for multilingual retrieval"""
    def __init__(self):
        self.model = SentenceTransformer("intfloat/multilingual-e5-base")

    def query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode([f"passage: {t}" for t in texts], convert_to_numpy=True).tolist()


class LaBSE:
    """LaBSE - strong cross-lingual alignment"""
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/LaBSE")

    def query(self, text: str) -> list[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()


class MuRIL:
    """MuRIL - Indic languages including Hindi"""
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MuRIL")

    def query(self, text: str) -> list[float]:
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def docs(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, convert_to_numpy=True).tolist()


EMBEDDERS = {
    "e5": E5,
    "labse": LaBSE,
    "muril": MuRIL,
}
