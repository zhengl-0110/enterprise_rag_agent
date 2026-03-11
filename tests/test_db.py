# test_db.py
from app.db.bm25_store import BM25Store
from app.db.chroma_client import VectorStore

print("=== 1. 测试 BM25 本地加载 ===")
bm25 = BM25Store()  # 它会自动加载刚才保存的 .pkl 文件
print(f"BM25 词典中总共有 {len(bm25.corpus_metadata)} 个子块记录")
if len(bm25.corpus_metadata) > 0:
    print("抽查第一个子块内容:", bm25.corpus_metadata[0]["content"][:50], "...")

print("\n=== 2. 测试 ChromaDB 本地加载 ===")
vector_store = VectorStore()
# 获取集合中的文档总数
count = vector_store.collection.count()
print(f"ChromaDB 向量库中总共有 {count} 条向量记录")
if count > 0:
    # 随便查 1 条数据出来看看元数据
    sample = vector_store.collection.peek(1)
    print("抽查一条向量的 Metadata (应包含 parent_id):", sample["metadatas"][0])
