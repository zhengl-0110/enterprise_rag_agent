import httpx  # 我们使用轻量级的 httpx 来发送异步 HTTP 请求
from typing import List, Dict, Any
import os
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# === 阿里云百炼 Rerank API 配置 ===
RERANK_API_KEY = os.getenv(
    "DASHSCOPE_API_KEY", "你的百炼API_KEY"
)  # 复用刚才的 Key 即可
# 百炼的 Reranker 接口地址与模型
RERANK_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
)
RERANK_MODEL = "qwen3-rerank"  # 阿里云主推的重排模型


class RerankService:
    def __init__(self):
        self.http_client = httpx.AsyncClient(timeout=10.0)

    async def rerank(
        self, query: str, documents: List[Dict[str, Any]], top_n: int = 5
    ) -> List[Dict[str, Any]]:
        """
        严格按照阿里云官方规范调用 qwen3-rerank 模型
        """
        if not documents:
            return []

        print(
            f"🎯 正在调用千问 {RERANK_MODEL} 对 {len(documents)} 篇文档进行精准打分..."
        )

        # 提取文本块
        texts = [doc["content"] for doc in documents]

        # 1. 严格按照官方 curl 的数据结构组装 payload
        payload = {
            "model": RERANK_MODEL,
            "input": {"query": query, "documents": texts},
            "parameters": {
                "return_documents": False,  # 我们本地已经有文档对象了，只需它返回 index 和 score 即可节省带宽
                "top_n": top_n,
            },
        }

        headers = {
            "Authorization": f"Bearer {RERANK_API_KEY}",
            "Content-Type": "application/json",
        }

        try:
            # 2. 发起 POST 请求
            response = await self.http_client.post(
                RERANK_URL, json=payload, headers=headers
            )
            response.raise_for_status()  # 检查 400/500 错误

            result_data = response.json()

            # 3. 解析百炼专属的返回结构 (嵌套在 output -> results 下面)
            reranked_results = result_data.get("output", {}).get("results", [])

            final_docs = []
            for item in reranked_results:
                original_index = item.get("index")
                score = item.get("relevance_score", 0.0)

                # 根据 API 返回的索引，从我们的原始候选集中把文档挑出来
                doc = documents[original_index].copy()
                doc["rerank_score"] = score
                final_docs.append(doc)

                print(
                    f"   -> 命中原候选集第 {original_index:02d} 篇，精排得分: {score:.4f}"
                )

            return final_docs

        except httpx.HTTPStatusError as exc:
            print(f"❌ Rerank API 调用失败: HTTP {exc.response.status_code}")
            print(
                f"详细报错信息: {exc.response.text}"
            )  # 打印出百炼网关返回的具体失败原因
            return documents[:top_n]  # 退化处理
        except Exception as e:
            print(f"❌ Rerank 发生未知错误: {e}")
            return documents[:top_n]
