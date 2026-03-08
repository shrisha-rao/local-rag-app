import weaviate
import uuid
from weaviate.util import get_valid_uuid
from typing import List, Dict, Any
import logging
from app.config import settings

logger = logging.getLogger(__name__)


def create_weaviate_client(url: str = None) -> weaviate.Client:
    url = url or settings.weaviate_url
    return weaviate.Client(url=url)


def get_schema(vectorizer: str = "none") -> Dict:
    return {
        "classes": [{
            "class":
            settings.weaviate_class,
            "description":
            "A generic document class",
            "vectorizer":
            vectorizer,
            "properties": [
                {
                    "name": "last_modified",
                    "dataType": ["text"],
                    "description": "Last modified date for the document",
                },
                {
                    "name": "text",
                    "dataType": ["text"],
                    "description": "Text content for the document",
                },
                # Add more properties if needed (player, position, etc.)
            ],
        }]
    }


def reset_schema(client: weaviate.Client):
    """Delete all existing schema and create new one."""
    client.schema.delete_all()
    schema = get_schema()
    client.schema.create(schema)
    logger.info("Weaviate schema reset and created.")


def index_documents(
    client: weaviate.Client,
    files: List[str],
    chunk_under_n_chars: int = 250,
    chunk_new_after_n_chars: int = 500,
) -> None:
    """Process each JSON file, chunk, compute embeddings, and upload to Weaviate."""
    from app.ingestion.chunker import get_chunks_from_json

    client.batch.configure(batch_size=100, dynamic=True, timeout_retries=3)
    for file_path in files:
        try:
            chunks, embeddings = get_chunks_from_json(
                file_path,
                chunk_under_n_chars,
                chunk_new_after_n_chars,
            )
        except Exception as e:
            logger.error(f"Failed to process {file_path}: {e}")
            continue

        logger.info(f"Uploading {len(chunks)} chunks from {file_path}")
        for chunk, vec in zip(chunks, embeddings):
            client.batch.add_data_object(
                data_object=chunk,
                class_name=settings.weaviate_class,
                uuid=get_valid_uuid(uuid.uuid4()),
                vector=vec.tolist(),  # weaviate expects list
            )
    client.batch.flush()
    logger.info("All documents indexed.")
