from typing import List, Dict, Any
from app.services.llm_service import LLMService


class QueryService:
    def __init__(self):
        self.llm = LLMService()

    async def route_query(self, query: str) -> dict:
        """
        利用大模型进行严格的意图识别，防止偏题与越界。
        """
        system_prompt = """你是一个企业级系统的流量路由器与安全门卫。请分析用户输入，并严格归类为以下三种意图之一：
        1. "rag": 查询公司制度、业务流程、文档定义等需要在静态知识库中检索的问题。
        2. "agent": 明确涉及设备状态诊断（如Error-404、500告警）、API查询的多步推理复杂任务。
        3. "off_topic": 任何与企业业务无关的内容。包括但不限于：写代码(Python/Java等)、通用世界常识、闲聊、天气、翻译、数学计算、政治等。

        请严格返回JSON格式：{"intent": "rag" 或 "agent" 或 "off_topic"}。
        绝不允许返回这三个之外的任何词！"""

        result = await self.llm.generate_json(system_prompt, query)
        # 容错兜底：如果模型解析失败（格式错误、Key缺失等）
        if "intent" not in result:
            # 在工业界，我们通常倾向于“安全第一”，所以默认走 off_topic
            # 但如果你希望系统更“热心”，可以保持为 rag
            print(f"⚠️ [Router Warning] 模型输出解析异常: {result}，触发兜底策略。")
            return {
                "intent": "off_topic",
                "reason": "Security Fallback: 模型解析异常，为防止越界攻击，默认拦截。",
            }

        # 额外校验：防止模型返回了我们定义之外的 intent
        valid_intents = ["rag", "agent", "off_topic"]
        if result["intent"] not in valid_intents:
            return {"intent": "off_topic", "reason": "Invalid Intent: 修正非法意图。"}

        return result

    async def rewrite_query(self, query: str) -> List[str]:
        """
        使用 LLM 对 Query 进行提纯与扩展
        """
        system_prompt = """你是一个专业的 Query 重写与提纯专家。
        用户的提问往往包含很多口语化的废话（如“你好”、“请问一下”、“啊”、“是怎样的”）。
        请分析用户的提问，提取出最核心的、标准的“核心检索词”放在第一位（这将用于系统底层的精准缓存匹配）。然后补充 1 个同义扩展词。
        请严格返回如下 JSON 格式：
        {"queries": ["核心检索词", "扩展问题1"]}
        例如输入“你好，请问一下公司的请假流程是什么啊？”，返回 {"queries": ["请假流程", "员工休假规定"]}。"""

        result = await self.llm.generate_json(system_prompt, query)

        queries = result.get("queries", [query])
        return queries if isinstance(queries, list) and len(queries) > 0 else [query]
