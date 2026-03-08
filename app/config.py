from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra='ignore')

    # Paths
    input_dir: str = Field("data/raw", env="INPUT_DIR")
    output_dir: str = Field("data/processed", env="OUTPUT_DIR")
    model_dir: str = Field("models", env="MODEL_DIR")

    # Weaviate
    weaviate_url: str = Field("http://localhost:8080", env="WEAVIATE_URL")
    weaviate_class: str = "Doc"

    # Embedding model - can also use Ollama for embeddings
    embedding_model_name: str = Field("all-MiniLM-L6-v2",
                                      env="EMBEDDING_MODEL")
    device: str = Field("cpu", env="DEVICE")

    # Chunking
    chunk_under_n_chars: int = 250
    chunk_new_after_n_chars: int = 500

    # Ollama LLM Settings (replaces llama-cpp)
    ollama_base_url: str = Field("http://localhost:11434",
                                 env="OLLAMA_BASE_URL")
    ollama_model: str = Field("llama2:7b", env="OLLAMA_MODEL")  # or phi3:mini
    ollama_temperature: float = Field(0.7, env="OLLAMA_TEMPERATURE")
    ollama_num_ctx: int = Field(2048, env="OLLAMA_NUM_CTX")

    # Option: Use Ollama for embeddings too
    use_ollama_embeddings: bool = Field(False, env="USE_OLLAMA_EMBEDDINGS")
    ollama_embedding_model: str = Field("nomic-embed-text",
                                        env="OLLAMA_EMBEDDING_MODEL")

    # not used
    llm_model_path: str = Field("models/llama-2-7b-chat.Q4_K_S.gguf",
                                env="LLM_MODEL_PATH")
    llm_n_ctx: int = 2048
    llm_n_gpu_layers: int = 0  # set >0 for GPU offloading
    llm_n_batch: int = 100
    llm_f16_kv: bool = True
    llm_verbose: bool = False


settings = Settings()
