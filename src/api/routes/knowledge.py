"""知识库管理接口 - 文档的上传、列出、删除"""

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from src.config import get_settings
from src.ingestion.loader import load_document
from src.ingestion.splitter import split_documents
from src.ingestion.indexer import KnowledgeIndexer

router = APIRouter(tags=["knowledge"])


class KnowledgeStats(BaseModel):
    """知识库统计信息"""

    collection_name: str
    document_count: int
    sources: list[str]


class UploadResponse(BaseModel):
    """文档上传响应"""

    filename: str
    chunks_added: int
    message: str


@router.get("/knowledge/stats")
async def get_stats() -> KnowledgeStats:
    """获取知识库统计信息"""
    indexer = KnowledgeIndexer()
    stats = indexer.get_collection_stats()
    sources = indexer.list_sources()
    return KnowledgeStats(
        collection_name=stats["collection_name"],
        document_count=stats["document_count"],
        sources=sources,
    )


@router.post("/knowledge/upload")
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """上传文档到知识库

    支持格式：.pdf, .md, .txt, .csv, .xlsx
    """
    supported = {".pdf", ".md", ".txt", ".csv", ".xlsx", ".xls"}
    suffix = Path(file.filename).suffix.lower()

    if suffix not in supported:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {suffix}，支持: {', '.join(supported)}",
        )

    # 保存上传文件到临时位置
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # 同时保存到 raw 目录留存
        settings = get_settings()
        raw_dir = Path(settings.raw_data_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest_path = raw_dir / file.filename
        shutil.copy2(tmp_path, str(dest_path))

        # 加载 → 分块 → 索引
        docs = load_document(tmp_path)
        for doc in docs:
            doc.metadata["source"] = file.filename
            doc.metadata["filename"] = file.filename

        chunks = split_documents(docs)
        indexer = KnowledgeIndexer()
        indexer.add_documents(chunks)

        return UploadResponse(
            filename=file.filename,
            chunks_added=len(chunks),
            message=f"成功上传并索引 {file.filename}，共 {len(chunks)} 个文本块",
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.delete("/knowledge/reset")
async def reset_knowledge():
    """重置知识库（删除所有文档）"""
    indexer = KnowledgeIndexer()
    indexer.delete_collection()
    return {"message": "知识库已重置"}


@router.post("/knowledge/search")
async def search_knowledge(query: str, top_k: int = 4):
    """搜索知识库（用于调试）"""
    indexer = KnowledgeIndexer()
    docs = indexer.search(query, k=top_k)
    return {
        "query": query,
        "results": [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in docs
        ],
    }
