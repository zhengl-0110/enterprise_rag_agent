import os
import json
import re
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# 默认使用 OpenAI 兼容格式。你可以随时将其替换为国内大厂（如硅基流动、阿里百炼、智谱等）的 API Key 和 Base URL
LLM_API_KEY = os.getenv("DASHSCOPE_API_KEY", "sk-your-test-key")
LLM_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = "qwen3.5-flash"  # 或 qwen-turbo, deepseek-chat 等


class LLMService:
    def __init__(self):
        # 使用 AsyncOpenAI 支持异步并发
        self.client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        """调用大模型并强制返回 JSON 格式解析（用于意图识别和重写）"""
        try:
            # 注意：在没有真实 API Key 的情况下测试，我们会在这里做一个 Mock（模拟）返回
            if LLM_API_KEY == "sk-your-test-key":
                return self._mock_llm_json_response(system_prompt, user_prompt)

            response = await self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,  # 偏向于稳定输出
            )
            raw_content = response.choices[0].message.content
            return self._parse_json(raw_content)
        except Exception as e:
            print(f"LLM 调用失败: {e}")
            return {}

    def _parse_json(self, text: str) -> dict:
        """剥离 Markdown 符号并解析 JSON"""
        try:
            # 有时 LLM 会输出 ```json ... ```，需要正则去掉
            text = re.sub(r"```json\s*", "", text)
            text = re.sub(r"```\s*", "", text)
            return json.loads(text.strip())
        except json.JSONDecodeError:
            print(f"JSON 解析失败，原始文本: {text}")
            return {}

    def _mock_llm_json_response(self, system_prompt: str, user_prompt: str) -> dict:
        """测试专用：当你没有 API Key 时，根据提示词模拟返回完美的 JSON"""
        if "意图识别" in system_prompt or "Router" in system_prompt:
            # 模拟意图识别
            if "你好" in user_prompt or "天气" in user_prompt:
                return {"intent": "off_topic", "reason": "用户在闲聊或询问无关信息"}
            elif "对比" in user_prompt or "诊断" in user_prompt:
                return {"intent": "agent", "reason": "需要多步推理或调用外部工具"}
            else:
                return {"intent": "rag", "reason": "标准的企业知识问答"}

        elif "Query 重写" in system_prompt or "Rewrite" in system_prompt:
            # 模拟 Query 重写
            return {
                "queries": [
                    user_prompt,
                    f"{user_prompt}的核心原理是什么",
                    f"关于{user_prompt}的企业级解决方案",
                ]
            }
        return {}
