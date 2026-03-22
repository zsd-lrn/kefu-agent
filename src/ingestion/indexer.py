"""ChromaDB 索引管理 - 文档的增删查管理"""

from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import Settings, get_settings
from src.llm_factory import create_embeddings


class KnowledgeIndexer:
    """知识库索引管理器，封装 ChromaDB 的 CRUD 操作"""

    def __init__(
        self,
        embeddings: Embeddings | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.embeddings = embeddings or create_embeddings(self.settings)
        self._persist_dir = self.settings.chroma_persist_dir
        self._collection_name = self.settings.chroma_collection_name

        Path(self._persist_dir).mkdir(parents=True, exist_ok=True)

    def get_vectorstore(self) -> Chroma:
        """获取 ChromaDB 向量存储实例"""
        return Chroma(
            collection_name=self._collection_name,
            embedding_function=self.embeddings,
            persist_directory=self._persist_dir,
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """添加文档到向量存储

        Args:
            documents: 要添加的文档列表

        Returns:
            添加的文档 ID 列表
        """
        vectorstore = self.get_vectorstore()
        ids = vectorstore.add_documents(documents)
        print(f"已添加 {len(ids)} 个文档块到知识库")
        return ids

    def search(
        self,
        query: str,
        k: int | None = None,
        filter_dict: dict | None = None,
    ) -> list[Document]:
        """相似度搜索

        Args:
            query: 查询文本
            k: 返回结果数量
            filter_dict: 元数据过滤条件

        Returns:
            相关文档列表
        """
        k = k or self.settings.retriever_top_k
        vectorstore = self.get_vectorstore()
        kwargs = {"k": k}
        if filter_dict:
            kwargs["filter"] = filter_dict
        return vectorstore.similarity_search(query, **kwargs)

    def get_collection_stats(self) -> dict:
        """获取知识库统计信息"""
        vectorstore = self.get_vectorstore()
        collection = vectorstore._collection
        return {
            "collection_name": self._collection_name,
            "document_count": collection.count(),
            "persist_dir": self._persist_dir,
        }

    def delete_collection(self) -> None:
        """删除整个集合（慎用）"""
        import chromadb

        client = chromadb.PersistentClient(path=self._persist_dir)
        try:
            client.delete_collection(self._collection_name)
            print(f"已删除集合: {self._collection_name}")
        except ValueError:
            print(f"集合不存在: {self._collection_name}")

    def list_sources(self) -> list[str]:
        """列出知识库中所有文档来源"""
        vectorstore = self.get_vectorstore()
        collection = vectorstore._collection
        result = collection.get(include=["metadatas"])
        sources = set()
        for meta in result.get("metadatas", []):
            if meta and "source" in meta:
                sources.add(meta["source"])
        return sorted(sources)
