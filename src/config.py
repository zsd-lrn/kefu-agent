"""统一配置管理模块，使用 pydantic-settings 读取环境变量"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """应用全局配置，从 .env 或环境变量自动加载"""

    # LLM Provider
    llm_provider: Literal["qwen", "deepseek", "openai", "ollama"] = "qwen"

    # 通义千问
    dashscope_api_key: str = ""
    qwen_model_name: str = "qwen-plus"

    # DeepSeek
    deepseek_api_key: str = ""
    deepseek_model_name: str = "deepseek-chat"

    # OpenAI
    openai_api_key: str = ""
    openai_model_name: str = "gpt-4o-mini"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model_name: str = "qwen2.5:7b"

    # Embedding
    embedding_model_name: str = "shibing624/text2vec-base-chinese-paraphrase"

    # RAG
    chunk_size: int = 500
    chunk_overlap: int = 50
    retriever_top_k: int = 4

    # ChromaDB
    chroma_persist_dir: str = str(BASE_DIR / "data" / "chroma_db")
    chroma_collection_name: str = "agricultural_products"

    # Service
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    gradio_port: int = 7860

    # LLM Parameters
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048

    # Data paths
    raw_data_dir: str = str(BASE_DIR / "data" / "raw")
    eval_data_dir: str = str(BASE_DIR / "data" / "eval")

    model_config = {
        "env_file": str(BASE_DIR / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


def get_settings() -> Settings:
    """获取全局配置单例"""
    return Settings()
