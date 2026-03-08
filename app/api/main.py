from fastapi import FastAPI
from pydantic import BaseModel
from app.rag.pipeline import question_answer
from app.ingestion.indexer import create_weaviate_client

app = FastAPI()
client = create_weaviate_client()


class Query(BaseModel):
    question: str


class Response(BaseModel):
    answer: str
    sources: list


@app.post("/ask", response_model=Response)
def ask(query: Query):
    answer, docs = question_answer(query.question, client)
    sources = [doc.page_content for doc in docs]
    return Response(answer=answer, sources=sources)


@app.get("/health")
def health():
    return {"status": "ok"}
