import os
import chromadb
from openai import OpenAI
from typing import List, Dict, Any
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# === 阿里云百炼 API 专属配置 ===
LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY", "你的百炼API_KEY")
LLM_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
# 使用百炼最新的 Embedding 模型
EMBEDDING_MODEL = "text-embedding-v3"


class VectorStore:
    def __init__(self, persist_directory: str = "data/chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)

        # 💡 工业界最佳实践：动态集合名称
        # 把模型名字写进表名里，这样以后如果你换了模型，它会自动建新表，绝不报错！
        collection_name = f"enterprise_rag_{EMBEDDING_MODEL.replace('-', '_')}"
        self.collection = self.client.get_or_create_collection(name=collection_name)

        # 初始化真实的 API 客户端 (数据库操作我们用同步的 OpenAI 客户端即可)
        self.llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """调用千问 API 生成语义向量（融合 L3 缓存与批处理机制）"""
        from app.services.cache_service import CacheService

        cache = CacheService()

        final_embeddings = [None] * len(texts)
        texts_to_fetch = []
        indices_to_fetch = []

        # 1. 查缓存 L3
        for i, text in enumerate(texts):
            cached_emb = cache.get_embedding(text)
            if cached_emb:
                final_embeddings[i] = cached_emb
            else:
                texts_to_fetch.append(text)
                indices_to_fetch.append(i)

        # 如果全部命中缓存，直接返回！
        if not texts_to_fetch:
            print(
                f"⚡ [Cache Hit L3] {len(texts)} 个向量全部命中本地缓存，跳过千问 Embedding API。"
            )
            return final_embeddings

        print(
            f"🚀 [Cache Miss L3] 共有 {len(texts_to_fetch)} 个文本块需调用千问 API (触发批处理)..."
        )

        # 2. 对未命中的执行批处理请求
        batch_size = 10
        fetched_embeddings = []
        for i in range(0, len(texts_to_fetch), batch_size):
            batch_texts = texts_to_fetch[i : i + batch_size]
            response = self.llm_client.embeddings.create(
                model=EMBEDDING_MODEL, input=batch_texts
            )
            fetched_embeddings.extend([data.embedding for data in response.data])

        # 3. 将新获取的向量写入缓存，并拼接到最终结果里
        for i, emb in enumerate(fetched_embeddings):
            original_idx = indices_to_fetch[i]
            final_embeddings[original_idx] = emb
            cache.set_embedding(texts_to_fetch[i], emb)  # 存入 L3 缓存

        return final_embeddings

    def add_documents(self, chunks: List[Dict[str, Any]]):
        """将子块向量化并存入 ChromaDB"""
        if not chunks:
            return

        texts = [chunk["content"] for chunk in chunks]
        ids = [chunk["chunk_id"] for chunk in chunks]

        metadatas = [
            {
                "parent_id": chunk.get("parent_id", ""),
                "source": chunk.get("metadata", {}).get("source", "unknown"),
                "type": chunk.get("metadata", {}).get("type", "child"),
            }
            for chunk in chunks
        ]

        # 获取真实向量
        embeddings = self.get_embeddings(texts)
        self.collection.add(
            embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids
        )
        print(
            f"✅ 成功将 {len(chunks)} 个真实语义向量写入 ChromaDB ({EMBEDDING_MODEL} 维度)"
        )

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索 ChromaDB 获取 Top-K 相似片段"""
        # 1. 将用户 Query 转化为真实向量
        query_embedding = self.get_embeddings([query])[0]

        # 2. 执行稠密向量检索 (由于是真实向量，这里的 distances 将非常具有参考价值)
        results = self.collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

        # 3. 格式化输出
        formatted_results = []
        if results["ids"] and len(results["ids"]) > 0:
            for i in range(len(results["ids"][0])):
                formatted_results.append(
                    {
                        "chunk_id": results["ids"][0][i],
                        "content": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "vector_distance": results["distances"][0][
                            i
                        ],  # 余弦距离，越小越相似
                    }
                )

        return formatted_results
