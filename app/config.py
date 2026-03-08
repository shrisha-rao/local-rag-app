import os
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # Paths
    input_dir: str = Field("data/raw", env="INPUT_DIR")
    output_dir: str = Field("data/processed", env="OUTPUT_DIR")
    model_dir: str = Field("models", env="MODEL_DIR")

    # Weaviate
    weaviate_url: str = Field("http://localhost:8080", env="WEAVIATE_URL")
    weaviate_class: str = "Doc"

    # Embedding model
    embedding_model_name: str = Field("all-MiniLM-L6-v2",
                                      env="EMBEDDING_MODEL")
    device: str = Field("cpu", env="DEVICE")  # "mps", "cuda", "cpu"

    # Chunking
    chunk_under_n_chars: int = 250
    chunk_new_after_n_chars: int = 500

    # LLM
    llm_model_path: str = Field("models/llama-2-7b-chat.Q4_K_S.gguf",
                                env="LLM_MODEL_PATH")
    llm_n_ctx: int = 2048
    llm_n_gpu_layers: int = 0  # set >0 for GPU offloading
    llm_n_batch: int = 100
    llm_f16_kv: bool = True
    llm_verbose: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
