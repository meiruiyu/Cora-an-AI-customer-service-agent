FROM python:3.11-slim
ARG INSTALL_MODEL=0
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    CORA_DB=/app/runtime/cora.sqlite3 CORA_BACKEND=demo \
    HF_HOME=/app/runtime/huggingface CORA_DEVICE=cpu
WORKDIR /app
COPY pyproject.toml ./
COPY cora ./cora
COPY training ./training
COPY evaluation ./evaluation
COPY data/upstream/retail_policy.md ./data/upstream/retail_policy.md
COPY data/upstream/tau2-bench-LICENSE ./data/upstream/tau2-bench-LICENSE
RUN if [ "$INSTALL_MODEL" = "1" ]; then \
      pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && \
      pip install --no-cache-dir '.[model]'; \
    else pip install --no-cache-dir .; fi
RUN useradd --create-home --uid 10001 cora && mkdir -p /app/runtime && chown -R cora:cora /app/runtime
USER cora
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn", "cora.api:app", "--host", "0.0.0.0", "--port", "8000"]
