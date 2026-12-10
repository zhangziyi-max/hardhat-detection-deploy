# ============================================================
# 基础镜像：Python 3.12（slim 版，不含编译器和文档）
# 不用 3.14：onnxruntime 的 wheel 通常滞后，3.12 兼容性最稳
# ============================================================
FROM python:3.12-slim

# PYTHONUNBUFFERED=1        让 print 和日志立即输出，不缓冲
# PYTHONDONTWRITEBYTECODE=1 不生成 .pyc，镜像更干净
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 先只复制依赖清单再装依赖：
# 依赖不变时这一层走缓存，改代码不会触发重新安装
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 再复制代码
# scripts/ 必须带上：detector.py 会 from ort_infer import ...
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/

# 声明端口（文档性质，实际映射在 docker run -p 时指定）
EXPOSE 8000

# 容器启动时执行的命令
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]