"""一键导入知识库脚本 - 将 data/raw/ 下的文档导入 ChromaDB"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_settings
from src.ingestion.loader import load_directory
from src.ingestion.splitter import split_documents
from src.ingestion.indexer import KnowledgeIndexer


def main():
    settings = get_settings()
    raw_dir = settings.raw_data_dir

    print("=" * 60)
    print("农副产品知识库导入工具")
    print("=" * 60)

    # 1. 加载文档
    print(f"\n[1/3] 加载文档目录: {raw_dir}")
    documents = load_directory(raw_dir)
    if not documents:
        print("未找到任何文档，请先运行 seed_data.py 生成示例数据")
        return

    print(f"共加载 {len(documents)} 个文档段")

    # 2. 文本分块
    print(f"\n[2/3] 文本分块 (chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})")
    chunks = split_documents(documents)
    print(f"分块后共 {len(chunks)} 个文本块")

    # 3. 导入向量数据库
    print(f"\n[3/3] 导入 ChromaDB ({settings.chroma_persist_dir})")
    indexer = KnowledgeIndexer()
    indexer.add_documents(chunks)

    # 统计
    stats = indexer.get_collection_stats()
    print(f"\n{'=' * 60}")
    print(f"导入完成！")
    print(f"  集合名称: {stats['collection_name']}")
    print(f"  文档总数: {stats['document_count']}")
    print(f"  存储目录: {stats['persist_dir']}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
