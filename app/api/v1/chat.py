from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from app.services.query_service import QueryService
from app.services.retrieval_service import RetrievalService
from app.services.rerank_service import RerankService
from app.services.llm_service import LLMService
from app.core.prompts import build_rag_prompt

router = APIRouter()

# 实例化所有核心服务
query_svc = QueryService()
retrieval_svc = RetrievalService()
rerank_svc = RerankService()
llm_svc = LLMService()


# 定义请求体结构
class ChatRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_query = request.query

    # === 1. 意图识别 (Router) ===
    route_res = await query_svc.route_query(user_query)
    intent = route_res.get("intent", "rag")

    # 如果是闲聊偏题，直接拦截返回标准话术
    if intent == "off_topic":
        return {
            "answer": "您好！我是企业智能助手。我目前专注于解答与企业知识库相关的问题。如果您有业务疑问，请随时向我提问！",
            "intent": "off_topic",
        }

    # 如果是 Agent，我们暂时返回提示（Day 5 再实现）
    if intent == "agent":
        return {
            "answer": "识别到这是一个复杂推理/对比问题，即将路由至 ReAct Agent 链路... (Day 5 建设中)",
            "intent": "agent",
        }

    # === 2. 核心 RAG 链路 ===
    try:
        # 2.1 Query 重写 (扩展问题)
        rewritten_queries = await query_svc.rewrite_query(user_query)
        target_query = rewritten_queries[0] if rewritten_queries else user_query

        # 2.2 Hybrid RAG 混合召回 (取扩大基数，比如取 10)
        hybrid_docs = await retrieval_svc.hybrid_search(target_query, top_k=10)

        if not hybrid_docs:
            return {"answer": "知识库中未检索到相关内容。", "intent": "rag"}

        # 2.3 Reranker 精排 (取最精准的 Top-K)
        final_docs = await rerank_svc.rerank(
            target_query, hybrid_docs, top_n=request.top_k
        )

        # 2.4 构建三层 Prompt
        import app.core.prompts as prompts_module

        system_prompt, user_prompt = prompts_module.build_rag_prompt(
            final_docs, user_query
        )
        print("[6] Prompt 构建完成，准备调用阿里云百炼 API...")
        # system_prompt, user_prompt = build_rag_prompt(final_docs, user_query)

        # 2.5 调用大模型生成最终回答
        response = await llm_svc.client.chat.completions.create(
            model="glm-5",  # 确保这里的模型名和上面保持一致
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # RAG 问答需要低温度，避免幻觉
        )

        final_answer = response.choices[0].message.content
        print("[7] 🎉 真实大模型生成完毕！")

        return {
            "answer": final_answer,
            "intent": "rag",
            "retrieved_docs": [
                doc["content"][:80] + "..." for doc in final_docs
            ],  # 返回摘要验证
        }

    except Exception as e:
        import traceback

        traceback.print_exc()  # 打印详细报错信息
        raise HTTPException(status_code=500, detail=f"问答生成失败: {str(e)}")
