import os
import random
import chromadb
from typing import List, Dict, Any


# 注意：这里我们保留了 Day 1 修改的 random 随机向量，方便你现在无 API Key 测试
class VectorStore:
    def __init__(self, persist_directory: str = "data/chroma_db"):
        # 初始化 Chroma 本地持久化客户端
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name="enterprise_rag")

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """临时测试用：模拟调用 API 获取向量"""
        # 模拟生成 1536 维的向量（对应常见大模型向量维度）
        return [[random.random() for _ in range(1536)] for _ in texts]

    def add_documents(self, chunks: List[Dict[str, Any]]):
        """将子块向量化并存入 ChromaDB"""
        if not chunks:
            return

        texts = [chunk["content"] for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]

        # 提取 metadata
        metadatas = [
            {
                "parent_id": chunk.get("parent_id", ""),
                "source": chunk.get("metadata", {}).get("source", "unknown"),
                "type": chunk.get("metadata", {}).get("type", "child"),
            }
            for chunk in chunks
        ]

        # 获取向量并存入向量库
        embeddings = self.get_embeddings(texts)
        self.collection.add(
            embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids
        )
        print(f"✅ 成功将 {len(chunks)} 个向量写入 ChromaDB")

    # ====== 下面这就是你刚刚缺失的 search 方法 ======
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索 ChromaDB 获取 Top-K 相似片段"""
        # 1. 将用户 Query 转化为向量
        query_embedding = self.get_embeddings([query])[0]

        # 2. 执行稠密向量检索
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

        # 3. 格式化输出，与 BM25 的输出结构保持一致
        formatted_results = []
        if results["ids"] and len(results["ids"]) > 0:
            for i in range(len(results["ids"][0])):
                formatted_results.append(
                    {
                        "chunk_id": results["ids"][0][i],
                        "content": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "vector_distance": results["distances"][0][i],  # 距离越小越相似
                    }
                )

        return formatted_results
