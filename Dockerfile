FROM python:3.12-slim

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 数据持久化目录
RUN mkdir -p /app/data/chroma_db /app/data/raw /app/data/eval

# 暴露端口
EXPOSE 8000 7860

# 默认启动 API 服务
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
