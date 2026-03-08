from llama_cpp import Llama
import os

os.environ['GGML_METAL'] = '0'

try:
    llm = Llama(
        model_path=
        "models/llama-2-7b-chat.Q2_K.gguf",  #"models/llama-2-7b-chat.Q2_K_S.gguf",
        n_ctx=128,
        verbose=True)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
