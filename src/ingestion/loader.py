"""多格式文档加载器 - 支持 PDF/Markdown/TXT/CSV"""

from pathlib import Path

from langchain_core.documents import Document


def load_document(file_path: str | Path) -> list[Document]:
    """根据文件扩展名自动选择加载器加载文档

    Args:
        file_path: 文档文件路径

    Returns:
        加载后的 Document 列表

    Raises:
        ValueError: 不支持的文件格式
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    metadata = {
        "source": str(file_path),
        "filename": file_path.name,
    }

    if suffix == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(str(file_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata.update(metadata)
        return docs

    elif suffix in (".md", ".txt"):
        text = file_path.read_text(encoding="utf-8")
        return [Document(page_content=text, metadata=metadata)]

    elif suffix == ".csv":
        from langchain_community.document_loaders import CSVLoader

        loader = CSVLoader(str(file_path), encoding="utf-8")
        docs = loader.load()
        for doc in docs:
            doc.metadata.update(metadata)
        return docs

    elif suffix in (".xlsx", ".xls"):
        import openpyxl

        wb = openpyxl.load_workbook(str(file_path), read_only=True)
        docs = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h) if h else f"col_{i}" for i, h in enumerate(rows[0])]
            for row in rows[1:]:
                row_text = " | ".join(
                    f"{headers[i]}: {str(cell)}" for i, cell in enumerate(row) if cell
                )
                if row_text.strip():
                    docs.append(
                        Document(
                            page_content=row_text,
                            metadata={**metadata, "sheet": sheet_name},
                        )
                    )
        wb.close()
        return docs

    else:
        raise ValueError(f"不支持的文件格式: {suffix}，支持 .pdf/.md/.txt/.csv/.xlsx")


def load_directory(dir_path: str | Path) -> list[Document]:
    """加载目录下所有支持格式的文档

    Args:
        dir_path: 文档目录路径

    Returns:
        所有文档合并后的 Document 列表
    """
    dir_path = Path(dir_path)
    supported_extensions = {".pdf", ".md", ".txt", ".csv", ".xlsx", ".xls"}
    all_docs = []

    for file_path in sorted(dir_path.rglob("*")):
        if file_path.suffix.lower() in supported_extensions:
            try:
                docs = load_document(file_path)
                all_docs.extend(docs)
                print(f"  已加载: {file_path.name} ({len(docs)} 段)")
            except Exception as e:
                print(f"  跳过: {file_path.name} - {e}")

    return all_docs
