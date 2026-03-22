"""Gradio 前端应用 - 农副产品 AI 客服界面"""

import json
import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import gradio as gr
import httpx

from src.config import get_settings

settings = get_settings()
API_BASE = f"http://localhost:{settings.api_port}"


# ============================
# 对话功能
# ============================

def chat_with_agent(message: str, history: list, session_id: str):
    """与 Agent 对话（通过 FastAPI 接口）"""
    if not message.strip():
        return history, history, session_id

    if not session_id:
        session_id = str(uuid.uuid4())

    try:
        with httpx.Client(timeout=120.0) as client:
            response = client.post(
                f"{API_BASE}/api/chat",
                json={
                    "message": message,
                    "session_id": session_id,
                    "stream": False,
                },
            )
            response.raise_for_status()
            data = response.json()
            answer = data.get("answer", "抱歉，服务暂时不可用。")
            session_id = data.get("session_id", session_id)

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})
        return history, history, session_id

    except httpx.ConnectError:
        error_msg = "无法连接到后端服务，请确保 FastAPI 服务已启动（make api）"
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": error_msg})
        return history, history, session_id
    except Exception as e:
        error_msg = f"请求失败: {str(e)}"
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": error_msg})
        return history, history, session_id


def clear_chat():
    """清空对话"""
    return [], [], str(uuid.uuid4())


# ============================
# 知识库管理功能
# ============================

def get_knowledge_stats():
    """获取知识库统计"""
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(f"{API_BASE}/api/knowledge/stats")
            resp.raise_for_status()
            data = resp.json()
            stats_text = (
                f"**集合名称**: {data['collection_name']}\n\n"
                f"**文档块数**: {data['document_count']}\n\n"
                f"**文档来源** ({len(data['sources'])} 个):\n"
            )
            for src in data["sources"]:
                stats_text += f"- {src}\n"
            return stats_text
    except httpx.ConnectError:
        return "无法连接后端服务，请先启动 FastAPI (make api)"
    except Exception as e:
        return f"获取失败: {e}"


def upload_knowledge_file(file):
    """上传文档到知识库"""
    if file is None:
        return "请选择要上传的文件"

    try:
        with httpx.Client(timeout=120.0) as client:
            with open(file.name, "rb") as f:
                resp = client.post(
                    f"{API_BASE}/api/knowledge/upload",
                    files={"file": (file.name.split("/")[-1], f)},
                )
                resp.raise_for_status()
                data = resp.json()
                return f"上传成功！{data['message']}"
    except httpx.ConnectError:
        return "无法连接后端服务，请先启动 FastAPI (make api)"
    except Exception as e:
        return f"上传失败: {e}"


def reset_knowledge():
    """重置知识库"""
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.delete(f"{API_BASE}/api/knowledge/reset")
            resp.raise_for_status()
            return "知识库已重置"
    except Exception as e:
        return f"重置失败: {e}"


def search_knowledge(query: str, top_k: int = 4):
    """搜索知识库"""
    if not query.strip():
        return "请输入搜索内容"
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{API_BASE}/api/knowledge/search",
                params={"query": query, "top_k": int(top_k)},
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if not results:
                return "未找到相关内容"
            text = ""
            for i, r in enumerate(results, 1):
                text += f"### 结果 {i}\n"
                text += f"**来源**: {r['metadata'].get('filename', 'N/A')}\n\n"
                text += f"{r['content'][:300]}...\n\n---\n\n"
            return text
    except Exception as e:
        return f"搜索失败: {e}"


# ============================
# 构建 Gradio UI
# ============================

def create_app() -> gr.Blocks:
    """创建 Gradio 应用"""

    with gr.Blocks(title="农小智 - 农副产品 AI 客服") as app:

        gr.Markdown(
            """
            # 农小智 - 农副产品智能客服
            基于 LangChain + LangGraph + ChromaDB 构建的 AI 客服系统，覆盖水果、蔬菜、粮食、畜禽、水产等农副产品知识。
            """
        )

        with gr.Tabs():
            # ---- Tab 1: 智能对话 ----
            with gr.TabItem("智能对话"):
                session_id = gr.State(value=str(uuid.uuid4()))
                chat_history_state = gr.State(value=[])

                chatbot = gr.Chatbot(
                    label="对话窗口",
                    height=500,
                    placeholder="你好！我是农小智，有什么关于农副产品的问题可以问我～",
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="输入消息",
                        placeholder="例如：苹果怎么保存比较好？",
                        scale=4,
                        show_label=False,
                    )
                    send_btn = gr.Button("发送", variant="primary", scale=1)

                with gr.Row():
                    clear_btn = gr.Button("清空对话")

                gr.Examples(
                    examples=[
                        "苹果怎么储存最好？",
                        "番茄的营养价值有哪些？",
                        "五常大米为什么出名？",
                        "怎么挑选新鲜的猪肉？",
                        "大白菜怎么保存一个冬天？",
                        "鲈鱼有什么营养？",
                    ],
                    inputs=msg_input,
                    label="试试这些问题",
                )

                # 事件绑定
                send_btn.click(
                    chat_with_agent,
                    inputs=[msg_input, chat_history_state, session_id],
                    outputs=[chatbot, chat_history_state, session_id],
                ).then(lambda: "", outputs=msg_input)

                msg_input.submit(
                    chat_with_agent,
                    inputs=[msg_input, chat_history_state, session_id],
                    outputs=[chatbot, chat_history_state, session_id],
                ).then(lambda: "", outputs=msg_input)

                clear_btn.click(
                    clear_chat,
                    outputs=[chatbot, chat_history_state, session_id],
                )

            # ---- Tab 2: 知识库管理 ----
            with gr.TabItem("知识库管理"):
                gr.Markdown("### 知识库状态")
                stats_display = gr.Markdown(value="点击下方按钮刷新状态")
                refresh_btn = gr.Button("刷新状态")
                refresh_btn.click(get_knowledge_stats, outputs=stats_display)

                gr.Markdown("### 上传文档")
                with gr.Row():
                    file_upload = gr.File(
                        label="选择文档（支持 PDF/MD/TXT/CSV/XLSX）",
                        file_types=[".pdf", ".md", ".txt", ".csv", ".xlsx"],
                    )
                    upload_btn = gr.Button("上传到知识库", variant="primary")
                upload_result = gr.Textbox(label="上传结果", interactive=False)
                upload_btn.click(
                    upload_knowledge_file,
                    inputs=file_upload,
                    outputs=upload_result,
                )

                gr.Markdown("### 搜索知识库（调试用）")
                with gr.Row():
                    search_input = gr.Textbox(
                        label="搜索内容",
                        placeholder="输入关键词搜索知识库...",
                        scale=3,
                    )
                    search_k = gr.Slider(
                        minimum=1, maximum=10, value=4, step=1,
                        label="返回数量",
                        scale=1,
                    )
                    search_btn = gr.Button("搜索", scale=1)
                search_result = gr.Markdown(value="")
                search_btn.click(
                    search_knowledge,
                    inputs=[search_input, search_k],
                    outputs=search_result,
                )

                gr.Markdown("### 危险操作")
                reset_btn = gr.Button("重置知识库", variant="stop")
                reset_result = gr.Textbox(label="操作结果", interactive=False)
                reset_btn.click(reset_knowledge, outputs=reset_result)

            # ---- Tab 3: 系统设置 ----
            with gr.TabItem("系统设置"):
                gr.Markdown("### 当前配置")
                gr.Markdown(
                    f"""
| 配置项 | 值 |
|--------|-----|
| LLM 提供商 | `{settings.llm_provider}` |
| LLM 模型 | `{getattr(settings, f'{settings.llm_provider}_model_name', 'N/A')}` |
| 嵌入模型 | `{settings.embedding_model_name}` |
| 分块大小 | {settings.chunk_size} |
| 分块重叠 | {settings.chunk_overlap} |
| 检索 Top-K | {settings.retriever_top_k} |
| LLM 温度 | {settings.llm_temperature} |
| API 端口 | {settings.api_port} |
| Gradio 端口 | {settings.gradio_port} |
                    """
                )

                gr.Markdown(
                    """
### 切换 LLM 说明

修改 `.env` 文件中的 `LLM_PROVIDER` 即可切换 LLM 后端：

```
# 通义千问（默认）
LLM_PROVIDER=qwen
DASHSCOPE_API_KEY=your_key

# DeepSeek
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your_key

# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key

# 本地 Ollama
LLM_PROVIDER=ollama
```

修改后重启服务即可生效。
                    """
                )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=settings.gradio_port,
        share=False,
    )
