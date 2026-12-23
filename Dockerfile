FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=80 \
    FASTEMBED_CACHE_PATH=/opt/fastembed E5_CACHE_PATH=/opt/e5
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag ./rag
COPY app.py .
# Bake the reranker and the quantized E5 encoder into the image so cold starts do not download models.
RUN python -c "from rag.search import reranker; reranker()" \
 && python -c "from rag import e5; e5.load()"
ENV HF_HUB_OFFLINE=1
CMD ["sh", "-c", "exec streamlit run app.py --server.address=0.0.0.0 --server.port=${PORT:-80} --server.headless=true --browser.gatherUsageStats=false"]
