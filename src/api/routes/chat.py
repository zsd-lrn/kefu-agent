"""对话接口 - 支持普通请求和 SSE 流式输出"""

import json
import uuid
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.agent.graph import create_agent
from src.agent.state import AgentState

router = APIRouter(tags=["chat"])

# 简单的会话记忆存储（生产环境应使用 Redis）
_session_store: dict[str, list] = {}


class ChatRequest(BaseModel):
    """对话请求"""

    message: str = Field(..., description="用户消息", min_length=1)
    session_id: str = Field(default="", description="会话 ID，为空则自动创建")
    stream: bool = Field(default=True, description="是否启用流式输出")


class ChatResponse(BaseModel):
    """对话响应"""

    answer: str
    session_id: str
    intent: str


@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    """对话接口

    支持两种模式：
    - stream=true: SSE 流式输出（默认）
    - stream=false: 一次性返回完整回答
    """
    session_id = request.session_id or str(uuid.uuid4())

    if request.stream:
        return StreamingResponse(
            _stream_chat(request.message, session_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Session-Id": session_id,
            },
        )
    else:
        answer, intent = await _sync_chat(request.message, session_id)
        return ChatResponse(
            answer=answer,
            session_id=session_id,
            intent=intent,
        )


async def _sync_chat(message: str, session_id: str) -> tuple[str, str]:
    """非流式对话"""
    history = _session_store.get(session_id, [])
    agent = create_agent()

    initial_state: AgentState = {
        "messages": history,
        "query": message,
        "intent": "product_query",
        "documents": [],
        "answer": "",
        "generation_count": 0,
    }

    result = agent.invoke(initial_state)
    answer = result.get("answer", "抱歉，我无法回答这个问题。")
    intent = result.get("intent", "unknown")

    # 更新会话历史
    _session_store[session_id] = result.get("messages", [])[-20:]

    return answer, intent


async def _stream_chat(message: str, session_id: str) -> AsyncGenerator[str, None]:
    """SSE 流式对话

    事件格式：
    - event: start — 开始生成
    - event: token — 回答的一部分
    - event: done — 生成完毕
    - event: error — 发生错误
    """
    try:
        # 发送开始事件
        yield _sse_event("start", {"session_id": session_id})

        history = _session_store.get(session_id, [])
        agent = create_agent()

        initial_state: AgentState = {
            "messages": history,
            "query": message,
            "intent": "product_query",
            "documents": [],
            "answer": "",
            "generation_count": 0,
        }

        result = agent.invoke(initial_state)
        answer = result.get("answer", "抱歉，我无法回答这个问题。")
        intent = result.get("intent", "unknown")

        # 模拟逐段输出（将回答按句分段发送）
        chunks = _split_answer_to_chunks(answer)
        for chunk in chunks:
            yield _sse_event("token", {"content": chunk})

        # 更新会话历史
        _session_store[session_id] = result.get("messages", [])[-20:]

        # 发送完成事件
        yield _sse_event("done", {
            "session_id": session_id,
            "intent": intent,
            "full_answer": answer,
        })

    except Exception as e:
        yield _sse_event("error", {"message": str(e)})


def _sse_event(event: str, data: dict) -> str:
    """格式化 SSE 事件"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _split_answer_to_chunks(answer: str) -> list[str]:
    """将回答拆分为发送块，按句子级别拆分"""
    import re

    sentences = re.split(r'(?<=[。！？；\n])', answer)
    chunks = [s for s in sentences if s.strip()]
    if not chunks:
        chunks = [answer]
    return chunks
