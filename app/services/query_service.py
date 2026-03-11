from typing import List, Dict, Any
from app.services.llm_service import LLMService


class QueryService:
    def __init__(self):
        self.llm = LLMService()

    async def route_query(self, query: str) -> Dict[str, str]:
        """
        判断用户意图，分为三类：rag (知识检索), agent (复杂推理), off_topic (偏题/闲聊)
        """
        system_prompt = """你是一个智能路由中枢（Router）。你需要判断用户的提问属于哪种类型，并严格返回 JSON 格式：
        1. "rag": 纯知识库问答（如“公司规定是什么”、“大模型怎么部署”）。
        2. "agent": 需要多步推理、数据对比或诊断（如“对比A和B”、“帮我诊断设备故障”）。
        3. "off_topic": 寒暄、闲聊或完全与工作无关的内容。
        返回格式必须是：{"intent": "rag|agent|off_topic", "reason": "判断理由"}"""

        result = await self.llm.generate_json(system_prompt, query)

        # 容错兜底：如果模型抽风解析失败，默认走 RAG
        if "intent" not in result:
            return {"intent": "rag", "reason": "默认兜底策略"}
        return result

    async def rewrite_query(self, query: str) -> List[str]:
        """
        使用 LLM 将单一 query 扩展为多个标准化 query，提升召回覆盖率。
        """
        system_prompt = """你是一个专业的 Query 重写专家（Query Rewriter）。
        请分析用户的原始提问，并生成 2 个同义或扩展的标准化检索词（包含原始提问共计 3 个），以提高在向量数据库中的召回率。
        请严格返回如下 JSON 格式：
        {"queries": ["原问题", "扩展问题1", "扩展问题2"]}"""

        result = await self.llm.generate_json(system_prompt, query)

        queries = result.get("queries", [query])
        # 如果模型没有返回有效的列表，则退化为只检索原问题
        return queries if isinstance(queries, list) and len(queries) > 0 else [query]
