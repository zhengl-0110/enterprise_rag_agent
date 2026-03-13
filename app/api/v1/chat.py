import time
import json
import asyncio
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional

from app.services.query_service import QueryService
from app.services.retrieval_service import RetrievalService
from app.services.rerank_service import RerankService
from app.services.llm_service import LLMService
from app.services.agent_service import AgentService
from app.services.cache_service import CacheService

router = APIRouter()

query_svc = QueryService()
retrieval_svc = RetrievalService()
rerank_svc = RerankService()
llm_svc = LLMService()
agent_svc = AgentService()
cache_svc = CacheService()


class ChatRequest(BaseModel):
    query: str
    top_k: Optional[int] = 3


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_query = request.query
    print(f"\n[1] 收到请求: {user_query}")

    async def event_generator():
        total_start = time.perf_counter()

        # 初始化耗时看板
        timings = {
            "router": "0ms",
            "rewrite": "0ms",
            "retrieval": "0ms",
            "rerank": "0ms",
            "llm": "0ms",
        }
        sources_data = []  # 初始化带有片段的溯源列表

        try:
            # ================= L1: Exact Match 缓存 =================
            cached_response = cache_svc.get_exact_match(user_query)
            if cached_response:
                yield f"data: {json.dumps({'status': 'info', 'msg': '⚡ 命中 Exact Match 缓存，极速响应...'})}\n\n"

                cached_answer = cached_response["answer"]
                for i in range(0, len(cached_answer), 5):
                    chunk = cached_answer[i : i + 5]
                    yield f"data: {json.dumps({'status': 'generating', 'chunk': chunk})}\n\n"
                    await asyncio.sleep(0.02)

                # 推送缓存的元数据
                total_time = f"{(time.perf_counter() - total_start)*1000:.2f}ms"
                yield f"data: {json.dumps({'status': 'meta', 'timings': timings, 'sources': cached_response.get('sources', []), 'total_time': total_time})}\n\n"
                yield f"data: {json.dumps({'status': 'done'})}\n\n"
                return

            # ================= 1. 意图识别 =================
            yield f"data: {json.dumps({'status': 'info', 'msg': '🧠 正在分析问题意图...'})}\n\n"
            t0 = time.perf_counter()
            route_res = await query_svc.route_query(user_query)
            timings["router"] = f"{(time.perf_counter() - t0)*1000:.2f}ms"
            intent = route_res.get("intent", "rag")

            if intent == "off_topic":
                yield f"data: {json.dumps({'status': 'generating', 'chunk': '您好！我是企业智能助手，目前仅专注于解答与企业知识库相关的问题。'})}\n\n"
                yield f"data: {json.dumps({'status': 'done'})}\n\n"
                return

            if intent == "agent":
                yield f"data: {json.dumps({'status': 'info', 'msg': '🤖 识别为复杂诊断，启动 ReAct 多步推理引擎...'})}\n\n"
                t_agent = time.perf_counter()
                final_answer = await agent_svc.run_agent(user_query)
                timings["llm"] = f"{(time.perf_counter() - t_agent)*1000:.2f}ms"

                for i in range(0, len(final_answer), 5):
                    chunk = final_answer[i : i + 5]
                    yield f"data: {json.dumps({'status': 'generating', 'chunk': chunk})}\n\n"
                    await asyncio.sleep(0.02)

                total_time = f"{(time.perf_counter() - total_start)*1000:.2f}ms"

                # 统一 Agent 的数据格式
                agent_sources = [
                    {
                        "name": "设备诊断 API (动态调用)",
                        "snippet": final_answer[:100] + "...",
                    }
                ]

                cache_svc.set_exact_match(
                    user_query,
                    {
                        "answer": final_answer,
                        "intent": "agent",
                        "sources": agent_sources,
                    },
                )

                yield f"data: {json.dumps({'status': 'meta', 'timings': timings, 'sources': agent_sources, 'total_time': total_time})}\n\n"
                yield f"data: {json.dumps({'status': 'done'})}\n\n"
                return

            # ================= 2. Query 重写 =================
            yield f"data: {json.dumps({'status': 'info', 'msg': '📝 正在提纯核心检索词...'})}\n\n"
            t0 = time.perf_counter()
            rewritten_queries = await query_svc.rewrite_query(user_query)
            target_query = rewritten_queries[0] if rewritten_queries else user_query
            timings["rewrite"] = f"{(time.perf_counter() - t0)*1000:.2f}ms"

            # ================= 3. RAG 核心链路 =================
            final_parent_docs = cache_svc.get_rerank_docs(target_query)

            if final_parent_docs:
                yield f"data: {json.dumps({'status': 'info', 'msg': '⚡ 命中精排知识缓存，准备生成解答...'})}\n\n"
            else:
                yield f"data: {json.dumps({'status': 'info', 'msg': '🔍 正在企业大库中进行混合并发召回...'})}\n\n"
                t0 = time.perf_counter()
                hybrid_docs = await retrieval_svc.hybrid_search(target_query, top_k=10)
                timings["retrieval"] = f"{(time.perf_counter() - t0)*1000:.2f}ms"

                if not hybrid_docs:
                    yield f"data: {json.dumps({'status': 'generating', 'chunk': '抱歉，知识库中未检索到相关内容。'})}\n\n"
                    yield f"data: {json.dumps({'status': 'done'})}\n\n"
                    return

                yield f"data: {json.dumps({'status': 'info', 'msg': '🎯 正在调用千问重排模型进行深度交叉精排...'})}\n\n"
                t0 = time.perf_counter()
                final_child_docs = await rerank_svc.rerank(
                    target_query, hybrid_docs, top_n=request.top_k
                )
                timings["rerank"] = f"{(time.perf_counter() - t0)*1000:.2f}ms"

                from app.api.v1.document import parent_db

                final_parent_docs = []
                seen_parent_ids = set()

                for child_doc in final_child_docs:
                    meta = child_doc.get("metadata", {})

                    # 💡 智能嗅探来源：尝试各种常见的元数据 Key
                    doc_source = (
                        meta.get("source")
                        or meta.get("filename")
                        or meta.get("file_name")
                        or meta.get("title")
                        or "企业知识规章制度库"
                    )

                    parent_id = meta.get("parent_id")

                    if (
                        parent_id
                        and parent_id in parent_db
                        and parent_id not in seen_parent_ids
                    ):
                        final_parent_docs.append(
                            {"content": parent_db[parent_id], "source": doc_source}
                        )
                        seen_parent_ids.add(parent_id)
                    elif not parent_id or parent_id not in parent_db:
                        # 确保子块直接返回时也带有来源
                        child_doc["source"] = doc_source
                        final_parent_docs.append(child_doc)

                cache_svc.set_rerank_docs(target_query, final_parent_docs)

            # 💡 提取带有原文片段的溯源列表 (只取前 3 个最相关的避免前端太臃肿)
            for doc in final_parent_docs[:3]:
                src_name = doc.get("source", "企业知识规章制度库")
                # 提取前 100 个字符作为预览片段，去掉多余的换行符
                snippet = (
                    doc.get("content", "")[:100].replace("\n", " ").strip() + "..."
                )
                sources_data.append({"name": src_name, "snippet": snippet})

            # ================= 4. LLM 流式生成 =================
            yield f"data: {json.dumps({'status': 'info', 'msg': '✨ 知识提取完毕，正在生成最终回答...'})}\n\n"

            import app.core.prompts as prompts_module

            system_prompt, user_prompt = prompts_module.build_rag_prompt(
                final_parent_docs, user_query
            )

            t0 = time.perf_counter()
            response_stream = await llm_svc.client.chat.completions.create(
                model="qwen3.5-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                stream=True,
            )

            full_answer = ""
            async for chunk in response_stream:
                content = chunk.choices[0].delta.content
                if content:
                    full_answer += content
                    yield f"data: {json.dumps({'status': 'generating', 'chunk': content})}\n\n"
            timings["llm"] = f"{(time.perf_counter() - t0)*1000:.2f}ms"

            total_time = f"{(time.perf_counter() - total_start)*1000:.2f}ms"

            # 🔥 核心：在结束前，推送包含耗时和来源的 meta 事件
            yield f"data: {json.dumps({'status': 'meta', 'timings': timings, 'sources': sources_data, 'total_time': total_time})}\n\n"

            cache_svc.set_exact_match(
                user_query,
                {"answer": full_answer, "intent": "rag", "sources": sources_data},
            )
            yield f"data: {json.dumps({'status': 'done'})}\n\n"

        except Exception as e:
            import traceback

            traceback.print_exc()
            yield f"data: {json.dumps({'status': 'error', 'msg': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
