import re
from typing import List, Dict, Any
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService
from app.services.rerank_service import RerankService


class AgentService:
    def __init__(self):
        self.llm = LLMService()
        self.retrieval = RetrievalService()
        self.reranker = RerankService()

        # 1. 定义 Agent 的“武器库”
        self.tools = {
            "Knowledge_Search": {
                "desc": "企业知识库检索工具。当你需要查询公司的规章制度、系统架构、理论知识、名词解释时，必须使用此工具。输入应该是精确的检索关键词。",
                "func": self._tool_knowledge_search,
            },
            "Device_Diagnosis_API": {
                "desc": "设备状态诊断工具。当你需要查询物理设备的实时运行状态，或者解析故障码（如 Error-404, 500等）时使用。输入应该是具体的故障码或设备ID。",
                "func": self._tool_device_diagnosis,
            },
        }

    async def _tool_knowledge_search(self, query: str) -> str:
        """工具1：调用我们 Day1-4 打造的真核 RAG 链路"""
        print(f"   [Agent 内部] 正在使用知识库检索工具搜索: {query}")
        # 1. 召回
        hybrid_docs = await self.retrieval.hybrid_search(query, top_k=10)
        if not hybrid_docs:
            return "知识库中未找到相关内容。"
        # 2. 精排
        final_docs = await self.reranker.rerank(query, hybrid_docs, top_n=5)
        # 3. 提取子块内容作为观察结果返回给 Agent
        return "\n".join([f"- {doc['content'][:200]}..." for doc in final_docs])

    async def _tool_device_diagnosis(self, query: str) -> str:
        """工具2：模拟调用外部系统的真实 API（比如你简历里的故障诊断）"""
        print(f"   [Agent 内部] 正在调用设备诊断 API 查询: {query}")
        if "404" in query:
            return "【API返回】告警级别：高。详情：设备网络连接中断，网关无响应，疑似光纤断裂或配置丢失。"
        elif "500" in query:
            return "【API返回】告警级别：极高。详情：设备主板温度达到 95 度，已触发硬件级自我保护停机。"
        return "【API返回】状态：正常。各项指标均处于绿色安全范围。"

    async def run_agent(self, user_query: str, max_iterations: int = 5) -> str:
        """
        核心 ReAct 循环：Thought -> Action -> Action Input -> Observation
        """
        # 组装工具说明
        tools_desc = "\n".join(
            [f"  - {name}: {info['desc']}" for name, info in self.tools.items()]
        )
        tool_names = ", ".join(self.tools.keys())

        # 构造极其严格的 ReAct System Prompt
        system_prompt = f"""你是一个高级企业诊断专家（Agent）。你的职责【仅限】于解答企业知识库相关问题和物理设备状态诊断。
你可以使用以下工具：

{tools_desc}

【绝对红线】：如果用户要求你写代码（如Python/C++）、闲聊、写诗、翻译或询问通用百科知识，你必须立即拒绝！在 Thought 中说明越界，并直接输出 Final Answer: 抱歉，我是企业智能数字员工，目前仅专注于解答设备诊断与企业知识库相关问题。

回答复杂问题时，你【必须】严格遵循以下格式：
Question: 用户提出的问题
Thought: 你必须在这里思考接下来要做什么
Action: 需要使用的工具名称，必须是 [{tool_names}] 中的一个
Action Input: 传入工具的具体查询词或参数
Observation: 工具返回的结果
... (Thought/Action/Action Input/Observation 的循环可以重复最多 5 次)
Thought: 我现在已经收集到足够的信息，知道最终答案了
Final Answer: 返回给用户的最终解答。

开始！"""

        # 这是 Agent 的“记忆画布”
        trajectory = f"Question: {user_query}\n"

        print("\n" + "🔥" * 25)
        print("🤖 [ReAct Agent 启动] 接管复杂任务，开始多步推理...")

        for i in range(max_iterations):
            print(f"🔄 [Agent 思考轮次 {i+1}]")

            # 让千问模型进行下一步思考
            response = await self.llm.client.chat.completions.create(
                model="qwen3.5-flash",  # 使用你的千问模型
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": trajectory},
                ],
                temperature=0.1,
                stop=[
                    "Observation:"
                ],  # 核心灵魂：遇到 Observation 就停下，把执行工具的权力交还给我们的代码！
            )

            llm_reply = response.choices[0].message.content.strip()
            # 兼容处理：有时模型还是会把 Observation: 打出来
            if llm_reply.endswith("Observation:"):
                llm_reply = llm_reply[: -len("Observation:")].strip()

            trajectory += llm_reply + "\n"
            print(f"{llm_reply}")

            # 检查是否得出最终答案
            if "Final Answer:" in llm_reply:
                final_answer = llm_reply.split("Final Answer:")[-1].strip()
                print("✅ [Agent 任务完成] 推理闭环，得出最终答案。")
                print("🔥" * 25 + "\n")
                return final_answer

            # 正则解析工具调用请求
            action_match = re.search(r"Action:\s*(.*?)(?:\n|$)", llm_reply)
            input_match = re.search(r"Action Input:\s*(.*?)(?:\n|$)", llm_reply)

            if action_match and input_match:
                action_name = action_match.group(1).strip()
                action_input = input_match.group(1).strip()

                # 执行工具
                if action_name in self.tools:
                    print(f"🔧 [执行工具] 调用 {action_name}(输入: {action_input})")
                    observation = await self.tools[action_name]["func"](action_input)
                else:
                    observation = f"错误: 工具 {action_name} 不存在，请使用 [{tool_names}] 中的工具。"

                # 将工具的执行结果写回记忆画布，供下一轮大模型阅读
                print(f"👁️ [观察结果] {observation[:60]}...")
                trajectory += f"Observation: {observation}\n"
            else:
                # 容错：如果大模型格式错乱，强行纠正它
                trajectory += "Observation: 格式错误，请严格使用 Action 和 Action Input 格式调用工具，或者输出 Final Answer。\n"

        print("⚠️ [Agent 中断] 达到最大思考轮次，为了保护系统性能已强制终止。")
        print("🔥" * 25 + "\n")
        return "抱歉，该问题过于复杂，系统在经过多次深入推理后仍未得到确切结果，已自动终止。"
