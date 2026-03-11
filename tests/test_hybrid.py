import sys
import os
import asyncio

# === 修复路径问题：动态获取项目的根目录 ===
# 当前文件所在目录是 tests，我们需要把上一级目录 enterprise_rag_agent 加入系统路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from app.services.retrieval_service import RetrievalService


async def main():
    # 模拟用户提问
    query = "基于大模型构建的企业级知识检索与智能推理系统"

    print(f"🔍 用户 Query: {query}\n")
    service = RetrievalService()

    print("=== 1. BM25 稀疏检索结果 (偏向关键词精确匹配) ===")
    bm25_res = await service.search_bm25_async(query, 3)
    for i, res in enumerate(bm25_res):
        # 修复 f-string 反斜杠报错：先在外部处理好字符串
        clean_text = res["content"][:40].replace("\n", "")
        print(f"[{i+1}] Score: {res.get('bm25_score', 0):.2f} | {clean_text}...")

    print("\n=== 2. Vector 稠密检索结果 (偏向语义匹配 - 目前是模拟随机) ===")
    vec_res = await service.search_vector_async(query, 3)
    for i, res in enumerate(vec_res):
        clean_text = res["content"][:40].replace("\n", "")
        print(f"[{i+1}] Dist: {res.get('vector_distance', 0):.4f} | {clean_text}...")

    print("\n=== 3. Hybrid RRF 融合排序结果 (集大成者) ===")
    hybrid_res = await service.hybrid_search(query, 3)
    for i, res in enumerate(hybrid_res):
        clean_text = res["content"][:40].replace("\n", "")
        print(
            f"Rank {i+1} [RRF Score: {res.get('rrf_score', 0):.4f}] | {clean_text}..."
        )


if __name__ == "__main__":
    asyncio.run(main())
