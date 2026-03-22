"""LLM 工厂模块 - 通过配置动态创建不同的 LLM 和 Embedding 实例"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from langchain_core.language_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings


def create_llm(settings: Settings | None = None) -> BaseChatModel:
    """根据 LLM_PROVIDER 配置创建对应的 Chat 模型实例

    支持的 provider:
        - qwen: 通义千问 (DashScope API)
        - deepseek: DeepSeek (OpenAI 兼容接口)
        - openai: OpenAI GPT
        - ollama: 本地 Ollama 服务
    """
    if settings is None:
        settings = get_settings()

    provider = settings.llm_provider
    common_kwargs = {
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }

    if provider == "qwen":
        from langchain_community.chat_models.tongyi import ChatTongyi

        return ChatTongyi(
            model=settings.qwen_model_name,
            dashscope_api_key=settings.dashscope_api_key,
            streaming=True,
            **common_kwargs,
        )

    elif provider == "deepseek":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.deepseek_model_name,
            api_key=settings.deepseek_api_key,
            base_url="https://api.deepseek.com/v1",
            streaming=True,
            **common_kwargs,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model_name,
            api_key=settings.openai_api_key,
            streaming=True,
            **common_kwargs,
        )

    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            model=settings.ollama_model_name,
            base_url=settings.ollama_base_url,
            **common_kwargs,
        )

    else:
        raise ValueError(f"不支持的 LLM provider: {provider}")


def create_embeddings(settings: Settings | None = None) -> Embeddings:
    """创建嵌入模型实例（本地 HuggingFace 模型）"""
    if settings is None:
        settings = get_settings()

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
