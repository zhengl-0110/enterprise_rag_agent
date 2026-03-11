import uvicorn
from fastapi import FastAPI
from app.api.v1 import document, chat

app = FastAPI(title="Enterprise RAG System API", version="1.0")

# 注册文档处理路由
app.include_router(document.router, prefix="/api/v1/docs", tags=["Knowledge Base"])
# 注册问答路由
app.include_router(chat.router, prefix="/api/v1", tags=["Chat"])  # <-- 2. 注册路由


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "System is running!"}


if __name__ == "__main__":
    # 使用 uvicorn 启动，开启热更新
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
