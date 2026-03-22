"""中文优化文本分块器"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_settings


def create_text_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """创建针对中文优化的文本分块器

    使用中文标点符号作为优先分隔符，确保分块在语义边界处断开。

    Args:
        chunk_size: 分块大小（字符数），默认从配置读取
        chunk_overlap: 分块重叠大小，默认从配置读取

    Returns:
        配置好的文本分块器
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    chinese_separators = [
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "……",
        "…",
        ". ",
        "! ",
        "? ",
        "; ",
        "，",
        ", ",
        " ",
        "",
    ]

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=chinese_separators,
        length_function=len,
        is_separator_regex=False,
    )


def split_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """将文档列表分块

    Args:
        documents: 原始文档列表
        chunk_size: 分块大小
        chunk_overlap: 分块重叠大小

    Returns:
        分块后的文档列表
    """
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    return splitter.split_documents(documents)
