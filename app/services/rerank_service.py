import os
import random
from typing import List, Dict, Any

# 真实场景可接入 Cohere API、硅基流动 BGE-Reranker API 等
RERANK_API_KEY = os.getenv("RERANK_API_KEY", "mock-key")


class RerankService:
    def __init__(self):
        pass

    async def rerank(
        self, query: str, documents: List[Dict[str, Any]], top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        对 Day 2 RRF 融合后的候选文档进行二次精排
        """
        if not documents:
            return []

        # 在没有真实 API 的情况下，我们使用一个极其简单的 Mock 逻辑：
        # 如果文档内容中包含 query 的字眼，分数就高；否则就给个随机分。
        # 实际生产中这里是发送 HTTP POST 给 Reranker 接口。

        if RERANK_API_KEY == "mock-key":
            return self._mock_rerank(query, documents, top_n)

        # ====== 真实 Reranker API 调用的伪代码参考 ======
        # payload = {
        #     "model": "bge-reranker-large",
        #     "query": query,
        #     "texts": [doc["content"] for doc in documents]
        # }
        # headers = {"Authorization": f"Bearer {RERANK_API_KEY}"}
        # response = await http_client.post("https://api.example.com/rerank", json=payload, headers=headers)
        # 拿到分数后，将 documents 按分数重新排序并返回 top_n

        return documents[:top_n]

    def _mock_rerank(
        self, query: str, documents: List[Dict[str, Any]], top_n: int
    ) -> List[Dict[str, Any]]:
        """测试用：模拟精排打分过程"""
        for doc in documents:
            # 简单的关键词命中加分逻辑，模拟模型交叉算分
            score = random.uniform(0.1, 0.5)
            # 假设 query 中的关键字符在文本中出现，大幅加分
            if query[:2] in doc["content"]:
                score += 0.4
            doc["rerank_score"] = score

        # 根据精排分数从高到低排序
        reranked_docs = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        return reranked_docs[:top_n]
