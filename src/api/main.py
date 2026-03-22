"""FastAPI 应用入口"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.chat import router as chat_router
from src.api.routes.knowledge import router as knowledge_router

app = FastAPI(
    title="农副产品 AI 客服系统",
    description="基于 LangChain + LangGraph + ChromaDB 的智能客服 API",
    version="1.0.0",
)

# CORS 配置，允许 Gradio 前端跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(chat_router, prefix="/api")
app.include_router(knowledge_router, prefix="/api")


@app.get("/")
async def root():
    return {
        "name": "农副产品 AI 客服系统",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}
