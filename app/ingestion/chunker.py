import json
from typing import List, Tuple, Dict, Any
import logging
import numpy as np
from unstructured.partition.json import partition_json
from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import DataSourceMetadata
from app.rag.embeddings import compute_embedding

logger = logging.getLogger(__name__)


def clean_element_metadata(elements):
    """Remove unnecessary metadata fields to keep chunks clean."""
    for element in elements:
        if not isinstance(element.metadata.data_source, DataSourceMetadata):
            if hasattr(element.metadata, "data_source"):
                delattr(element.metadata, "data_source")
        if hasattr(element.metadata, "coordinates"):
            delattr(element.metadata, "coordinates")
    return elements


def get_chunks_from_json(
    json_path: str,
    chunk_under_n_chars: int = 250,
    chunk_new_after_n_chars: int = 500,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Load JSON, partition, chunk, compute embeddings."""
    elements = partition_json(filename=json_path)
    elements = clean_element_metadata(elements)

    chunks = chunk_by_title(
        elements,
        combine_under_n_chars=chunk_under_n_chars,
        new_after_n_chars=chunk_new_after_n_chars,
    )

    chunk_dicts = []
    for chunk in chunks:
        chunk_dicts.append({
            "last_modified": chunk.metadata.last_modified,
            "text": chunk.text,
            # you could also add filename, page number, etc.
        })

    texts = [c["text"] for c in chunk_dicts]
    embeddings = compute_embedding(texts)
    return chunk_dicts, embeddings
