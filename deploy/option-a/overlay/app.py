import os

# Configuration is fixed for this entry point, including after an Azure revision change.
for name in ("REDIS_URL", "CHROMA_HOST", "HF_API_KEY", "HF_TOKEN", "OPENROUTER_API_KEY",
             "GROQ_API_KEY", "OPENAI_API_KEY"):
    os.environ.pop(name, None)
os.environ.update(PYTHON_DOTENV_DISABLED="1", ALLOW_EXTERNAL_TEXT="false",
                  ALLOW_EXTERNAL_VISION="false", HF_HUB_OFFLINE="1",
                  EMBEDDING_LOCAL_FILES_ONLY="true", RERANKER_LOCAL_FILES_ONLY="true",
                  LOCAL_HASH_EMBEDDINGS="0", DISABLE_RERANKER="0",
                  ENABLE_LOCAL_LLM_FALLBACK="true")

from ui.app import main

if __name__ == "__main__":
    main()
