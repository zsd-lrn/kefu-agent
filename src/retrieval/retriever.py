"""RAG 检索器 - 封装 ChromaDB 的检索能力"""

from langchain_core.documents import Document

from src.config import Settings, get_settings
from src.ingestion.indexer import KnowledgeIndexer


class AgriProductRetriever:
    """农产品知识库检索器

    封装 ChromaDB 向量检索，支持 top_k 配置和元数据过滤。
    提供 invoke() 接口以兼容 LangChain LCEL 管道调用风格。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        top_k: int | None = None,
        filter_dict: dict | None = None,
    ):
        self._settings = settings or get_settings()
        self._indexer = KnowledgeIndexer(settings=self._settings)
        self._top_k = top_k or self._settings.retriever_top_k
        self._filter_dict = filter_dict

    def invoke(self, query: str) -> list[Document]:
        """执行相似度检索

        Args:
            query: 用户查询文本

        Returns:
            最相关的文档列表
        """
        return self._indexer.search(
            query=query,
            k=self._top_k,
            filter_dict=self._filter_dict,
        )

    def __call__(self, query: str) -> list[Document]:
        return self.invoke(query)


def get_retriever(settings: Settings | None = None) -> AgriProductRetriever:
    """获取农产品检索器实例"""
    return AgriProductRetriever(settings=settings)
