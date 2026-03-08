import streamlit as st
import os
import subprocess
from pathlib import Path
from typing import Tuple

# Import our project modules
from app.config import settings
from app.ingestion.loader import run_unstructured_ingest, collect_json_files
from app.ingestion.indexer import create_weaviate_client, reset_schema, index_documents
from app.rag.pipeline import question_answer
from app.rag.embeddings import get_embedding_model
from app.rag.generator import get_llm

# Page configuration
st.set_page_config(page_title="Local RAG Demo", page_icon="📚", layout="wide")


# -------------------------------------------------------------------
# Helper functions (cached)
# -------------------------------------------------------------------
@st.cache_resource
def get_weaviate_client():
    """Return a Weaviate client (cached)."""
    return create_weaviate_client()


@st.cache_resource
def get_llm_cached():
    """Return the LLM (cached)."""
    return get_llm()


@st.cache_resource
def get_embedder_cached():
    """Return the embedding model (cached)."""
    return get_embedding_model()


# -------------------------------------------------------------------
# Sidebar – instructions and status
# -------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://unstructured.io/wp-content/uploads/2022/09/unstructured_logo.png",
        width=200)
    st.title("Local RAG Demo")
    st.markdown("---")
    st.header("📋 Instructions")
    st.markdown("""
    1. **Start Weaviate**  
       Run `docker-compose up -d` in the `docker/` folder.
    2. **Upload documents** (PDF, DOCX, TXT, MD) in the *Ingest* tab.
    3. **Click 'Start Ingestion'** – the pipeline will:
       - Extract text with `unstructured-ingest`
       - Chunk the text
       - Compute embeddings
       - Index everything in Weaviate
    4. **Ask questions** in the *Ask* tab.
    """)
    st.markdown("---")
    st.subheader("⚙️ Configuration")
    st.write(f"**Input dir:** `{settings.input_dir}`")
    st.write(f"**Output dir:** `{settings.output_dir}`")
    st.write(f"**Weaviate URL:** `{settings.weaviate_url}`")
    st.write(f"**Embedding model:** `{settings.embedding_model_name}`")
    st.write(f"**LLM model:** `{Path(settings.llm_model_path).name}`")

# -------------------------------------------------------------------
# Check Weaviate connectivity
# -------------------------------------------------------------------
try:
    client = get_weaviate_client()
    client.schema.get()  # simple ping
    weaviate_ok = True
except Exception as e:
    weaviate_ok = False
    st.sidebar.error(
        "❌ Weaviate not reachable. Start Docker and run `docker-compose up -d`."
    )

if weaviate_ok:
    st.sidebar.success("✅ Connected to Weaviate")
else:
    st.sidebar.warning(
        "⚠️ Weaviate connection failed – ingestion and querying will not work."
    )

# -------------------------------------------------------------------
# Main tabs
# -------------------------------------------------------------------
tab1, tab2 = st.tabs(["📥 Ingest Documents", "❓ Ask Questions"])

# ---------- Tab 1: Ingestion ----------
with tab1:
    st.header("Upload and Ingest Your Documents")

    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files (PDF, DOCX, TXT, MD, etc.)",
        type=['pdf', 'docx', 'txt', 'md'],
        accept_multiple_files=True,
        help="Files will be saved to the 'data/raw/' folder.")

    if uploaded_files:
        # Save files to input directory
        input_dir = Path(settings.input_dir)
        input_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded_files:
            file_path = input_dir / f.name
            with open(file_path, "wb") as buffer:
                buffer.write(f.getbuffer())
        st.success(f"✅ {len(uploaded_files)} file(s) saved to `{input_dir}`")

    # Ingestion button
    if st.button("🚀 Start Ingestion", type="primary",
                 disabled=not weaviate_ok):
        if not weaviate_ok:
            st.error("Weaviate is not available. Please start Weaviate first.")
        else:
            # Create output directory
            output_dir = Path(settings.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # We'll capture logs in an expander
            log_placeholder = st.empty()
            with st.status("Ingestion in progress...",
                           expanded=True) as status:
                st.write(
                    "**Step 1/4:** Running unstructured-ingest (this may take a while)..."
                )
                try:
                    # Run unstructured-ingest (subprocess)
                    stdout, stderr = run_unstructured_ingest(
                        input_path=settings.input_dir,
                        output_dir=settings.output_dir,
                        num_processes=2)
                    st.write("✅ unstructured-ingest completed")

                    # Show output in an expander
                    with st.expander("View unstructured-ingest logs"):
                        st.text(stdout)
                        if stderr:
                            st.error(stderr)

                    # Step 2: Collect JSON files
                    st.write("**Step 2/4:** Collecting JSON outputs...")
                    json_files = collect_json_files(settings.output_dir)
                    st.write(f"Found {len(json_files)} JSON file(s)")

                    # Step 3: Reset Weaviate schema (optional – here we always reset)
                    st.write("**Step 3/4:** Resetting Weaviate schema...")
                    reset_schema(client)
                    st.write("✅ Schema reset")

                    # Step 4: Index documents
                    st.write("**Step 4/4:** Indexing chunks into Weaviate...")
                    index_documents(
                        client,
                        json_files,
                        chunk_under_n_chars=settings.chunk_under_n_chars,
                        chunk_new_after_n_chars=settings.
                        chunk_new_after_n_chars)
                    st.write("✅ Indexing complete")

                    # Final success
                    status.update(label="✅ Ingestion successful!",
                                  state="complete")
                    st.balloons()

                except Exception as e:
                    st.error(f"❌ Ingestion failed: {e}")
                    status.update(label="❌ Ingestion failed", state="error")

# ---------- Tab 2: Question Answering ----------
with tab2:
    st.header("Ask Questions About Your Documents")

    if not weaviate_ok:
        st.warning(
            "Weaviate is not connected. Please start Weaviate and ingest documents first."
        )
    else:
        # Show number of indexed chunks (if any)
        try:
            agg = client.query.aggregate(
                settings.weaviate_class).with_meta_count().do()
            doc_count = agg['data']['Aggregate'][
                settings.weaviate_class][0]['meta']['count']
            if doc_count == 0:
                st.info(
                    "📭 No documents indexed yet. Go to the 'Ingest' tab first."
                )
            else:
                st.success(f"📊 **{doc_count}** chunks available for search.")
        except Exception:
            st.warning(
                "Could not retrieve document count. Ensure schema exists and documents are indexed."
            )

        question = st.text_input(
            "Enter your question:",
            placeholder=
            "e.g., Summarise the scouting report for Jonathan Taylor")
        if st.button("💬 Ask", type="primary") and question:
            with st.spinner("Thinking..."):
                try:
                    answer, docs = question_answer(question, client)
                    st.markdown("### Answer")
                    st.write(answer)

                    with st.expander("📄 View source documents"):
                        for i, doc in enumerate(docs):
                            st.markdown(f"**Source {i+1}**")
                            st.write(doc.page_content)
                            st.divider()
                except Exception as e:
                    st.error(f"Error during QA: {e}")

# -------------------------------------------------------------------
# Footer
# -------------------------------------------------------------------
st.divider()
st.caption(
    "Powered by [Unstructured](https://unstructured.io), [LangChain](https://langchain.com), [Weaviate](https://weaviate.io), and [Llama 2](https://ai.meta.com/llama/)"
)
