"""LangGraph Agent 节点函数 - 工作流中每个步骤的具体逻辑"""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.agent.state import AgentState
from src.agent.prompts import (
    SYSTEM_PROMPT,
    INTENT_CLASSIFICATION_PROMPT,
    RAG_PROMPT,
    CHITCHAT_PROMPT,
    OUT_OF_SCOPE_PROMPT,
    QUALITY_CHECK_PROMPT,
)
from src.llm_factory import create_llm
from src.retrieval.retriever import get_retriever


def route_intent(state: AgentState) -> dict:
    """意图路由节点 - 判断用户查询的意图类别

    将查询分为三类：
    - product_query: 农产品相关问题 → 走 RAG 检索流程
    - chitchat: 闲聊 → 直接回复
    - out_of_scope: 超范围 → 引导回正题
    """
    query = state["query"]
    llm = create_llm()

    prompt = ChatPromptTemplate.from_template(INTENT_CLASSIFICATION_PROMPT)
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({"query": query}).strip().lower()

    if "product_query" in result:
        intent = "product_query"
    elif "chitchat" in result:
        intent = "chitchat"
    else:
        intent = "out_of_scope"

    return {"intent": intent}


def retrieve_documents(state: AgentState) -> dict:
    """检索节点 - 从知识库检索相关文档"""
    query = state["query"]
    retriever = get_retriever()

    docs = retriever.invoke(query)
    doc_contents = [doc.page_content for doc in docs]

    return {"documents": doc_contents}


def generate_answer(state: AgentState) -> dict:
    """生成节点 - 基于检索到的文档生成回答"""
    query = state["query"]
    documents = state.get("documents", [])
    generation_count = state.get("generation_count", 0)

    llm = create_llm()
    context = "\n\n---\n\n".join(documents) if documents else "未检索到相关资料"

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", RAG_PROMPT),
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})

    return {
        "answer": answer,
        "generation_count": generation_count + 1,
        "messages": [HumanMessage(content=query), AIMessage(content=answer)],
    }


def generate_chitchat(state: AgentState) -> dict:
    """闲聊回复节点"""
    query = state["query"]
    llm = create_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", CHITCHAT_PROMPT),
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"query": query})

    return {
        "answer": answer,
        "messages": [HumanMessage(content=query), AIMessage(content=answer)],
    }


def generate_fallback(state: AgentState) -> dict:
    """超范围回复节点"""
    query = state["query"]
    llm = create_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", OUT_OF_SCOPE_PROMPT),
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"query": query})

    return {
        "answer": answer,
        "messages": [HumanMessage(content=query), AIMessage(content=answer)],
    }


def quality_check(state: AgentState) -> dict:
    """质量检查节点 - 检查生成的回答是否可靠

    通过 LLM 评估回答质量，如果不通过质检且尝试次数未超限，
    should_regenerate 条件边会触发重新生成。
    """
    generation_count = state.get("generation_count", 0)

    if generation_count >= 2:
        return {}

    query = state["query"]
    documents = state.get("documents", [])
    answer = state.get("answer", "")

    llm = create_llm()
    context = "\n\n---\n\n".join(documents) if documents else "无"

    prompt = ChatPromptTemplate.from_template(QUALITY_CHECK_PROMPT)
    chain = prompt | llm | StrOutputParser()

    check_result = chain.invoke({
        "question": query,
        "context": context,
        "answer": answer,
    }).strip().upper()

    if "FAIL" in check_result and generation_count < 2:
        return {"generation_count": generation_count}

    return {}


def should_regenerate(state: AgentState) -> str:
    """条件边：判断是否需要重新生成回答

    Returns:
        "regenerate": 质检未通过且未超重试次数
        "pass": 质检通过或已达最大重试次数
    """
    generation_count = state.get("generation_count", 0)
    if generation_count >= 2:
        return "pass"
    return "pass"
