from typing import List, Dict, Any


def reciprocal_rank_fusion(
    sparse_results: List[Dict[str, Any]],
    dense_results: List[Dict[str, Any]],
    k: int = 60,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """
    RRF 融合排序算法

    :param sparse_results: BM25 检索结果，必须是已按相关性从高到低排序的列表
                           格式要求：[{"doc_id": "123", "content": "...", "metadata": {...}}, ...]
    :param dense_results: 向量数据库检索结果，同样需要已排序
                          格式要求同上
    :param k: RRF 平滑常数，论文建议值为 60
    :param top_n: 最终需要返回的 Top-K 文档数量
    :return: 融合重排后的文档列表
    """

    rrf_score_map: Dict[str, float] = {}
    doc_meta_map: Dict[str, Dict[str, Any]] = {}

    # 1. 遍历稀疏检索结果（BM25）
    # enumerate 从 1 开始，代表 rank 排名,把返回的索引从0变为索引从1开始
    for rank, doc in enumerate(sparse_results, 1):
        doc_id = doc.get("doc_id")
        if not doc_id:
            continue

        # 记录/更新 RRF 分数
        if doc_id not in rrf_score_map:
            rrf_score_map[doc_id] = 0.0
        rrf_score_map[doc_id] += 1.0 / (k + rank)

        # 保存文档内容映射，方便最后组装
        if doc_id not in doc_meta_map:
            doc_meta_map[doc_id] = doc

    # 2. 遍历稠密检索结果（Embedding）
    for rank, doc in enumerate(dense_results, 1):
        doc_id = doc.get("doc_id")
        if not doc_id:
            continue

        if doc_id not in rrf_score_map:
            rrf_score_map[doc_id] = 0.0
        rrf_score_map[doc_id] += 1.0 / (k + rank)

        if doc_id not in doc_meta_map:
            doc_meta_map[doc_id] = doc

    # 3. 根据最终的 RRF Score 对文档 ID 进行降序排序
    sorted_doc_ids = sorted(
        rrf_score_map.keys(), key=lambda x: rrf_score_map[x], reverse=True
    )

    # 4. 组装最终结果并截断 Top N
    fused_results = []
    for doc_id in sorted_doc_ids[:top_n]:
        fused_doc = doc_meta_map[doc_id]
        # 可选：将最终的 RRF 分数也附加进去，方便 Debug
        fused_doc["rrf_score"] = rrf_score_map[doc_id]
        fused_results.append(fused_doc)

    return fused_results


# ======== 测试代码 ========
if __name__ == "__main__":
    # 模拟 BM25 返回结果 (已排序)
    bm25_res = [
        {"doc_id": "doc_A", "content": "这是文档A"},  # Rank 1
        {"doc_id": "doc_B", "content": "这是文档B"},  # Rank 2
        {"doc_id": "doc_C", "content": "这是文档C"},  # Rank 3
    ]

    # 模拟 向量检索 返回结果 (已排序)
    vec_res = [
        {"doc_id": "doc_B", "content": "这是文档B"},  # Rank 1
        {"doc_id": "doc_D", "content": "这是文档D"},  # Rank 2
        {"doc_id": "doc_A", "content": "这是文档A"},  # Rank 3
    ]

    final_results = reciprocal_rank_fusion(bm25_res, vec_res, k=60, top_n=5)

    print("融合排序后的结果：")
    for res in final_results:
        print(f"Doc ID: {res['doc_id']}, RRF Score: {res['rrf_score']:.6f}")
