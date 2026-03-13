from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# 导入你的路由...
from app.api.v1 import chat, document

app = FastAPI(title="企业级 RAG 智能体系统")

# ====== 新增：配置跨域 CORS ======
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有前端地址访问（生产环境可以换成具体的域名）
    allow_credentials=True,
    allow_methods=["*"],  # 允许 POST, GET, OPTIONS 等所有方法
    allow_headers=["*"],  # 允许所有请求头
)
# =================================

# 注册路由
app.include_router(chat.router, prefix="/api/v1")
app.include_router(document.router, prefix="/api/v1/docs")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
