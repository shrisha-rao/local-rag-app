from langchain.vectorstores import Weaviate
from langchain.vectorstores.weaviate import Weaviate
import weaviate
from app.config import settings


def get_vectorstore(client: weaviate.Client = None) -> Weaviate:
    if client is None:
        client = weaviate.Client(settings.weaviate_url)
    return Weaviate(client,
                    settings.weaviate_class,
                    "text",
                    attributes=["last_modified"])
