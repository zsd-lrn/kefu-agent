# 农小智 - 农副产品 AI 智能客服系统

基于 **LangChain + LangGraph + ChromaDB + Gradio** 构建的端到端 AI 客服系统，专注于农副产品领域知识问答。

## 系统架构

```
用户 → Gradio UI → FastAPI(SSE) → LangGraph Agent → ChromaDB(RAG) → LLM(通义千问)
                                        ↓
                               意图路由 → 检索 → 生成 → 质检
```

### 核心特性

- **RAG 知识问答**：基于 ChromaDB 向量检索 + LLM 生成，准确回答农产品相关问题
- **LangGraph 工作流**：有状态的 Agent 编排，支持意图路由、质量检查、多轮对话
- **多 LLM 切换**：通过环境变量一键切换通义千问 / DeepSeek / OpenAI / Ollama
- **端到端评估**：内置 RAGAS 评测框架，量化 RAG 质量
- **流式输出**：FastAPI SSE + Gradio 流式显示，实时响应体验
- **知识库管理**：支持 PDF/MD/TXT/CSV/Excel 多格式文档上传
- **Docker 部署**：一键 Docker Compose 启动

### 知识覆盖

水果、蔬菜、粮食作物、畜禽产品、水产品等农副产品的：
- 品种介绍与产区分布
- 营养价值与功效
- 选购指南与质量标准
- 储存方法与注意事项

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 核心框架 | LangChain + LangGraph | LCEL 表达式语言 + 有状态工作流 |
| LLM | 通义千问 (DashScope) | 默认，支持切换 DeepSeek/OpenAI/Ollama |
| 向量数据库 | ChromaDB | 嵌入式，零运维，内置持久化 |
| 嵌入模型 | text2vec-base-chinese | 本地运行，中文优化 |
| 后端 | FastAPI | REST + SSE 流式 |
| 前端 | Gradio | Chat UI + 知识库管理 + 系统设置 |
| 评估 | RAGAS | Faithfulness / Relevancy / Precision |
| 部署 | Docker Compose | API + Frontend 双容器编排 |

## 快速开始

### 前置条件

- Python 3.10+
- 通义千问 API Key（[申请地址](https://dashscope.console.aliyun.com/)）

### 1. 克隆项目

```bash
cd kefu-agent
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填写你的 API Key
# 至少需要配置 DASHSCOPE_API_KEY
```

### 3. 一键初始化

```bash
make setup
```

这将自动执行：安装依赖 → 生成示例数据 → 导入知识库

### 4. 启动服务

```bash
# 开发模式（同时启动前后端）
make dev

# 或分别启动
make api        # 启动 FastAPI 后端 (http://localhost:8000)
make frontend   # 启动 Gradio 前端 (http://localhost:7860)
```

### 5. 访问

- **前端界面**: http://localhost:7860
- **API 文档**: http://localhost:8000/docs
- **健康检查**: http://localhost:8000/health

## Docker 部署

```bash
# 构建并启动
make docker

# 停止
make docker-down
```

## 项目结构

```
kefu-agent/
├── src/                        # 核心源码
│   ├── config.py               # 统一配置管理
│   ├── llm_factory.py          # LLM 工厂（多后端切换）
│   ├── ingestion/              # 数据采集与知识构建
│   │   ├── loader.py           # 多格式文档加载
│   │   ├── splitter.py         # 中文优化文本分块
│   │   └── indexer.py          # ChromaDB 索引管理
│   ├── retrieval/              # RAG 检索
│   │   └── retriever.py        # 向量检索器
│   ├── agent/                  # LangGraph Agent
│   │   ├── graph.py            # 状态图工作流
│   │   ├── nodes.py            # 节点逻辑
│   │   ├── prompts.py          # Prompt 模板
│   │   └── state.py            # 状态定义
│   ├── api/                    # FastAPI 服务
│   │   ├── main.py             # 应用入口
│   │   └── routes/             # 路由
│   │       ├── chat.py         # 对话接口 (SSE)
│   │       └── knowledge.py    # 知识库管理
│   └── evaluation/             # 端到端评估
│       └── evaluate.py         # RAGAS 评测
├── frontend/
│   └── app.py                  # Gradio 前端
├── data/
│   ├── raw/                    # 原始文档
│   └── eval/                   # 评测数据
├── scripts/
│   ├── seed_data.py            # 生成示例数据
│   └── ingest.py               # 知识库导入
├── docker-compose.yml
├── Dockerfile
├── Makefile
└── requirements.txt
```

## 切换 LLM

修改 `.env` 文件中的 `LLM_PROVIDER`：

```bash
# 通义千问（默认）
LLM_PROVIDER=qwen
DASHSCOPE_API_KEY=sk-xxx

# DeepSeek
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-xxx

# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxx

# 本地 Ollama
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL_NAME=qwen2.5:7b
```

## 命令参考

```bash
make help       # 查看所有可用命令
make install    # 安装 Python 依赖
make seed       # 生成示例农产品数据
make ingest     # 导入知识库到 ChromaDB
make api        # 启动 FastAPI 后端
make frontend   # 启动 Gradio 前端
make dev        # 开发模式（前后端同时启动）
make eval       # 运行端到端评测
make docker     # Docker 构建并启动
make clean      # 清理生成的数据
make setup      # 一键初始化
```

## 评测

内置 22 条农产品领域评测问答对，覆盖水果、蔬菜、粮食、畜禽、水产五大类。

```bash
make eval
```

评测维度（RAGAS）：
- **Faithfulness**: 回答是否忠实于检索上下文
- **Answer Relevancy**: 回答与问题的相关性
- **Context Precision**: 检索上下文的精确度

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | 对话接口（支持 SSE 流式） |
| GET | `/api/knowledge/stats` | 知识库统计 |
| POST | `/api/knowledge/upload` | 上传文档 |
| POST | `/api/knowledge/search` | 搜索知识库 |
| DELETE | `/api/knowledge/reset` | 重置知识库 |
| GET | `/health` | 健康检查 |

## License

MIT
