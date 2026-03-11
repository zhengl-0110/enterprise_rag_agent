import sys
import os
import asyncio

# 将项目根目录加入环境路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from app.services.query_service import QueryService
from app.services.retrieval_service import RetrievalService
from app.services.rerank_service import RerankService


async def main():
    query_svc = QueryService()
    retrieval_svc = RetrievalService()
    rerank_svc = RerankService()

    # 测试用例 1：闲聊 / 偏题
    print("=== 1. 测试路由器 (Router) ===")
    q1 = "你好啊，今天天气真不错"
    route_res = await query_svc.route_query(q1)
    print(
        f"输入: {q1}\n输出: 意图=[{route_res['intent']}], 理由=[{route_res['reason']}]\n"
    )

    # 测试用例 2：知识问答全链路
    q2 = "什么是大模型？"
    print("=== 2. 测试 Query 重写 (Rewrite) ===")
    rewrite_res = await query_svc.rewrite_query(q2)
    print(f"原问题: {q2}\n扩展为: {rewrite_res}\n")

    print("=== 3. 模拟全链路检索 (Rewrite -> Hybrid RAG -> Rerank) ===")
    # 3.1 这里理论上应该是对重写后的 3 个 Query 分别召回再去重，为了演示简明，我们拿第一个重写的 query 去搜
    target_query = rewrite_res[0] if rewrite_res else q2

    # 3.2 调用昨天的 Hybrid RAG，获取较多候选 (比如取 10 个)
    print("执行 Hybrid RAG 召回 (获取 10 个粗排候选)...")
    hybrid_docs = await retrieval_svc.hybrid_search(target_query, top_k=10)
    print(f"成功召回 {len(hybrid_docs)} 篇融合文档。")

    # 3.3 送入精排模型，掐尖获取 Top 3
    print("\n执行 Reranker 精排 (选取最精准的 Top 3)...")
    final_docs = await rerank_svc.rerank(target_query, hybrid_docs, top_n=3)

    for i, doc in enumerate(final_docs):
        clean_text = doc["content"][:50].replace("\n", "")
        print(
            f"🏆 Rank {i+1} [精排分: {doc.get('rerank_score', 0):.4f}] | 原RRF分: {doc.get('rrf_score', 0):.4f}"
        )
        print(f"   内容片段: {clean_text}...\n")


if __name__ == "__main__":
    asyncio.run(main())
