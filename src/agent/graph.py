"""LangGraph 工作流定义 - 农产品客服 Agent 的状态图编排"""

from langgraph.graph import StateGraph, END

from src.agent.state import AgentState
from src.agent.nodes import (
    route_intent,
    retrieve_documents,
    generate_answer,
    generate_chitchat,
    generate_fallback,
    quality_check,
    should_regenerate,
)


def _route_by_intent(state: AgentState) -> str:
    """根据意图分类结果路由到不同的处理分支"""
    intent = state.get("intent", "out_of_scope")
    if intent == "product_query":
        return "retrieve"
    elif intent == "chitchat":
        return "chitchat"
    else:
        return "fallback"


def build_graph() -> StateGraph:
    """构建农产品客服 Agent 的 LangGraph 工作流

    工作流：
        START → route_intent → {
            product_query → retrieve → generate → quality_check → END
            chitchat → generate_chitchat → END
            out_of_scope → generate_fallback → END
        }
    """
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("route_intent", route_intent)
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("generate", generate_answer)
    workflow.add_node("chitchat", generate_chitchat)
    workflow.add_node("fallback", generate_fallback)
    workflow.add_node("quality_check", quality_check)

    # 设置入口
    workflow.set_entry_point("route_intent")

    # 意图路由 → 条件分支
    workflow.add_conditional_edges(
        "route_intent",
        _route_by_intent,
        {
            "retrieve": "retrieve",
            "chitchat": "chitchat",
            "fallback": "fallback",
        },
    )

    # 检索 → 生成
    workflow.add_edge("retrieve", "generate")

    # 生成 → 质检
    workflow.add_edge("generate", "quality_check")

    # 质检 → 条件分支（重新生成 or 结束）
    workflow.add_conditional_edges(
        "quality_check",
        should_regenerate,
        {
            "regenerate": "generate",
            "pass": END,
        },
    )

    # 闲聊 → 结束
    workflow.add_edge("chitchat", END)

    # 超范围 → 结束
    workflow.add_edge("fallback", END)

    return workflow


def create_agent():
    """创建编译后的 Agent 实例，可直接调用"""
    workflow = build_graph()
    return workflow.compile()


# 便捷的对话函数
def chat(query: str, history: list | None = None) -> str:
    """与农产品客服 Agent 对话

    Args:
        query: 用户查询
        history: 对话历史

    Returns:
        Agent 回答文本
    """
    agent = create_agent()

    initial_state: AgentState = {
        "messages": history or [],
        "query": query,
        "intent": "product_query",
        "documents": [],
        "answer": "",
        "generation_count": 0,
    }

    result = agent.invoke(initial_state)
    return result.get("answer", "抱歉，我无法回答这个问题。")
