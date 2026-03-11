def build_rag_prompt(context_docs: list, query: str) -> tuple[str, str]:
    """
    构建三层 Prompt 架构：
    1. System Prompt: 明确角色、规则与边界
    2. Context Prompt: 注入检索到的上下文
    3. Task Prompt: 明确任务要求
    """

    # 1. System Prompt (系统角色与禁止编造指令)
    system_prompt = """你是一个专业的企业级知识问答助手。
    你的核心原则是：【必须严格基于提供的参考文档回答问题】。
    如果参考文档中包含了答案，请提取并结构化地输出；
    如果参考文档中没有充分的信息，请直接回答“抱歉，根据目前的知识库，我无法准确回答该问题”，绝不允许自己编造或联想任何信息。"""

    # 2. Context Prompt (组装检索到的文档片段)
    # 工业界理想状态是提取 parent_id 对应的父块，为了快速跑通 MVP，我们先直接拼接子块内容
    context_text = ""
    for i, doc in enumerate(context_docs):
        clean_content = doc.get("content", "").strip()
        context_text += f"\n--- 文档片段 {i+1} ---\n{clean_content}\n"

    # 3. Task Prompt (任务组装)
    user_prompt = f"""【参考文档】
{context_text}

【用户提问】
{query}

【任务要求】
请基于上述参考文档，详细、准确地回答用户的提问。如果文档中有多个要点，请使用分点形式呈现。"""

    return system_prompt, user_prompt
