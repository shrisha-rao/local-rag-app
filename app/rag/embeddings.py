from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np
from app.config import settings

_model = None


def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model_name,
                                     device=settings.device)
    return _model


def compute_embedding(text: Union[str, List[str]]) -> np.ndarray:
    """Compute embeddings for a single text or a list of texts."""
    model = get_embedding_model()
    return model.encode(text, device=settings.device)
