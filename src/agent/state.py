"""LangGraph Agent 状态定义"""

from typing import Annotated, Literal
from typing_extensions import TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Agent 工作流状态

    Attributes:
        messages: 对话历史（自动追加）
        query: 当前用户查询
        intent: 意图分类结果
        documents: 检索到的相关文档
        answer: 生成的回答
        generation_count: 生成尝试次数（用于质检循环控制）
    """

    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    intent: Literal["product_query", "chitchat", "out_of_scope"]
    documents: list[str]
    answer: str
    generation_count: int
