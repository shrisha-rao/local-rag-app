from typing import Tuple, List
from langchain.schema import Document
from langchain.prompts import PromptTemplate
import weaviate
from app.rag.embeddings import compute_embedding
from app.rag.retriever import get_vectorstore
from app.rag.generator import get_llm
from app.config import settings


def question_answer(
        question: str,
        client: weaviate.Client = None) -> Tuple[str, List[Document]]:
    """Retrieve similar docs and generate answer."""
    vectorstore = get_vectorstore(client)
    llm = get_llm()

    # Retrieve
    embedding = compute_embedding(question)
    similar_docs = vectorstore.max_marginal_relevance_search_by_vector(
        embedding, k=4)

    # Build prompt
    context = "\n\n".join([doc.page_content for doc in similar_docs])
    prompt_template = PromptTemplate.from_template(
        """Given context about the subject, answer the question based on the context provided to the best of your ability.
Context: {context}
Question: {question}
Answer:""")
    prompt = prompt_template.format(context=context, question=question)

    # Generate
    answer = llm(prompt)
    return answer, similar_docs
