from langchain.llms import LlamaCpp
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from app.config import settings

_llm = None


def get_llm():
    global _llm
    if _llm is not None:
        return _llm

    callback_manager = CallbackManager([StreamingStdOutCallbackHandler()
                                        ]) if settings.llm_verbose else None

    _llm = LlamaCpp(
        model_path=settings.llm_model_path,
        n_gpu_layers=settings.llm_n_gpu_layers,
        n_batch=settings.llm_n_batch,
        n_ctx=settings.llm_n_ctx,
        f16_kv=settings.llm_f16_kv,
        callback_manager=callback_manager,
        verbose=settings.llm_verbose,
    )
    return _llm
