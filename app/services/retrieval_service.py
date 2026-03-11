import asyncio
from typing import List, Dict, Any
from app.db.bm25_store import BM25Store
from app.db.chroma_client import VectorStore
from app.utils.rrf import reciprocal_rank_fusion


class RetrievalService:
    def __init__(self):
        # 初始化两大检索引擎
        self.bm25_store = BM25Store()
        self.vector_store = VectorStore()

    async def search_bm25_async(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """将同步的 BM25 查询包装为异步"""
        # 如果是计算密集型任务，生产环境推荐使用 asyncio.to_thread
        return await asyncio.to_thread(self.bm25_store.search, query, top_k)

    async def search_vector_async(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """将稠密检索包装为异步"""
        return await asyncio.to_thread(self.vector_store.search, query, top_k)

    async def hybrid_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        核心逻辑：并发执行双路召回，并使用 RRF 融合
        """
        # 1. 扩大底层检索的召回数量 (通常取最终 Top-K 的 2 倍或更多)
        fetch_k = top_k * 2

        # 2. 并发执行！极大缩短响应时间
        bm25_results, vector_results = await asyncio.gather(
            self.search_bm25_async(query, top_k=fetch_k),
            self.search_vector_async(query, top_k=fetch_k),
        )

        # 3. 统一主键名称 (RRF 算法需要依靠统一的 'doc_id' 来识别同一篇文档)
        for doc in bm25_results:
            doc["doc_id"] = doc["chunk_id"]
        for doc in vector_results:
            doc["doc_id"] = doc["chunk_id"]

        # 4. 执行 RRF 融合排序算法
        fused_results = reciprocal_rank_fusion(
            sparse_results=bm25_results, dense_results=vector_results, k=60, top_n=top_k
        )

        return fused_results
