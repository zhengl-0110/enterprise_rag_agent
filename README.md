# 🏢 企业级智能数字员工 (Enterprise AI Agent & RAG System)

本项目是一个基于**大语言模型 (LLM)** 和**检索增强生成 (RAG)** 技术构建的工业级企业问答与设备故障诊断引擎。项目摒弃了传统的“玩具级” RAG 架构，从零实现了**父子块切分、双路并发召回、多步推理 Agent、大模型精排以及三级极速缓存**，并在前端实现了流式打字机效果与知识溯源展示。

## 🌟 核心架构与业务痛点解决

### 1. 🧠 Agentic 多步推理 (ReAct)
* **痛点**：传统 RAG 只能查静态文档，无法处理动态的系统告警（如 Error-404）和跨域组合问题。
* **解决**：自研轻量级 ReAct Agent 引擎。通过严格的 System Prompt 约束，让 LLM 学会“思考(Thought) -> 行动(Action) -> 观察(Observation)”，可自主调度【知识库检索】与【设备状态 API】进行多步推理。
* **防御机制**：在 Router 层与 Agent 层设立双重护栏（Guardrails），彻底杜绝大模型写代码、闲聊等越界行为，保障企业内网安全。

### 2. 🚀 双路并发召回与 RRF 融合 (Hybrid Retrieval)
* **痛点**：单靠向量检索（Embedding）无法精准匹配商品编号、人名等专有名词；而纯 BM25 稀疏检索又缺乏语义泛化能力。
* **解决**：采用 `BM25` + `Qwen text-embedding-v3` 异步并发双路召回。底层手写 `RRF (Reciprocal Rank Fusion)` 融合算法（公式：`1 / (rank + 60)`），完美兼顾精确匹配与语义匹配。

### 3. 🎯 深度交叉精排 (Reranker)
* **痛点**：双塔召回模型精度不足，导致最终送给 LLM 的上下文往往包含噪声。
* **解决**：全面接入阿里云 `Qwen3-Rerank` 模型进行二次重排。将候选集精度从粗排的 ~70% 提升至 **95% 以上**，实现语义级别的降维打击。

### 4. ⚡ 极限性能优化 (三级缓存机制)
* **痛点**：大模型 API 调用耗时极长，高频重复提问导致系统吞吐量极低（单次检索生成长达 20-30 秒）。
* **解决**：设计并实现了类 Redis 的三层缓存防线：
    * **L1 Exact Match (精确匹配)**：端到端拦截，耗时压缩至 **< 2ms**。
    * **L2 Rerank Docs (精排缓存)**：结合 Query 提纯（Normalization），拦截语义相同但表述不同的查询，跳过耗时的检索与精排链路。
    * **L3 Embedding Cache (向量缓存)**：配合批处理机制（Batch Size=10），解决海量文档向量化时的 API 速率限制（Rate Limit）报错。

### 5. 🌊 极致 UX：流式交互与知识溯源 (SSE Streaming)
* **解决**：后端采用 FastAPI 的 `StreamingResponse` 建立 Server-Sent Events (SSE) 长连接。将意图识别、检索、精排等后端“思考状态”实时透传给前端，并以打字机模式流式输出最终回答（TTFB 降至 1s 内）。
* **透明度**：在生成结束后，通过 Meta JSON 独立推送知识溯源片段（Snippet）与各阶段执行耗时，建立极强的用户信任感（且不额外消耗模型 Token）。

---

## 🛠️ 技术栈 (Tech Stack)

* **后端架构**: FastAPI (Python 3.10+), Pydantic, asyncio (并发控制)
* **大模型驱动**: 阿里云百炼 API (Qwen-Turbo, text-embedding-v3, qwen3-rerank)
* **向量与持久化**: ChromaDB (本地向量存储), Jieba (倒排索引分词)
* **文档预处理**: PyMuPDF, python-docx, Parent-Child Chunking (父子块切割策略)
* **前端交互**: React 18, Vite, SSE 解析机制

---

<img width="885" height="499" alt="image" src="https://github.com/user-attachments/assets/7b73e607-5110-47e0-8d82-842480a881bd" />


## 🚀 快速启动指南

### 1. 环境准备
```bash
git clone [https://github.com/zhengl-0110/enterprise_rag_agent.git](https://github.com/zhengl-0110/enterprise-rag-agent.git)
cd enterprise-rag-agent
# 推荐使用虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
