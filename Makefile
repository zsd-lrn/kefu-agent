.PHONY: install seed ingest api frontend dev eval docker docker-down clean help setup venv stop

VENV := .venv
PYTHON := $(VENV)/bin/python3
PIP := $(VENV)/bin/pip3

# 默认目标
help:
	@echo "============================================"
	@echo "  农副产品 AI 客服系统 - 命令列表"
	@echo "============================================"
	@echo ""
	@echo "  make install     创建虚拟环境并安装依赖"
	@echo "  make seed        生成示例农产品数据"
	@echo "  make ingest      导入知识库到 ChromaDB"
	@echo "  make api         启动 FastAPI 后端服务"
	@echo "  make frontend    启动 Gradio 前端"
	@echo "  make dev         同时启动前后端（开发模式）"
	@echo "  make eval        运行端到端评测"
	@echo "  make docker      Docker Compose 构建并启动"
	@echo "  make docker-down 停止 Docker 服务"
	@echo "  make clean       清理生成的数据"
	@echo "  make setup       一键初始化（安装+生成数据+导入知识库）"
	@echo ""

# 创建虚拟环境
venv:
	@if [ ! -d "$(VENV)" ]; then \
		echo "创建虚拟环境..."; \
		python3 -m venv $(VENV); \
		echo "虚拟环境已创建: $(VENV)/"; \
	fi

# 安装依赖
install: venv
	$(PIP) install --upgrade pip -i https://mirrors.aliyun.com/pypi/simple/
	$(PIP) install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 生成示例数据
seed: venv
	$(PYTHON) scripts/seed_data.py

# 导入知识库
ingest: venv
	$(PYTHON) scripts/ingest.py

# 一键初始化
setup: install seed ingest
	@echo "初始化完成！运行 make dev 启动服务"

# 启动 API 后端
api: venv
	HF_ENDPOINT=https://hf-mirror.com $(VENV)/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# 启动 Gradio 前端
frontend: venv
	$(PYTHON) frontend/app.py

# 停止所有服务
stop:
	@-fuser -k 8000/tcp 2>/dev/null || true
	@-fuser -k 7860/tcp 2>/dev/null || true
	@sleep 1
	@echo "所有服务已停止"

# 开发模式（后台启动 API，前台启动 Gradio）
dev: venv stop
	@echo "启动 API 服务（后台）..."
	HF_ENDPOINT=https://hf-mirror.com $(VENV)/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload &
	@sleep 3
	@echo "启动 Gradio 前端..."
	HF_ENDPOINT=https://hf-mirror.com $(PYTHON) frontend/app.py

# 运行评测
eval: venv
	$(PYTHON) src/evaluation/evaluate.py

# Docker 构建并启动
docker:
	docker compose up --build -d
	@echo "服务已启动:"
	@echo "  API:      http://localhost:8000"
	@echo "  Frontend: http://localhost:7860"
	@echo "  API Docs: http://localhost:8000/docs"

# 停止 Docker 服务
docker-down:
	docker compose down

# 清理
clean:
	rm -rf data/chroma_db/*
	rm -rf data/eval/eval_report.txt
	rm -rf data/eval/eval_results.json
	@echo "已清理生成的数据"
