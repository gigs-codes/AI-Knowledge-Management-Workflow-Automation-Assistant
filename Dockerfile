# AI Knowledge Management Assistant - serving image.
# Runs the FastAPI app. Offline by default (no API key needed); set
# AKMA_LLM_PROVIDER=openai + OPENAI_API_KEY to route through ChatGPT.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    AKMA_KB_DIR=/app/data/knowledge_base \
    AKMA_INDEX_DIR=/app/outputs/index

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY data/ ./data/

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "akma.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
