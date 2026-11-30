# Price Optimization dashboard (Streamlit) + training code.
#
#   docker build -t price-optimizer .
#   docker run --rm -p 8501:8501 price-optimizer      # http://localhost:8501
#
# Or with compose:  docker compose up app  /  docker compose run --rm train
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependencies first so code changes don't invalidate this layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 1000 app

# Only what the dashboard and training need (see .dockerignore).
COPY --chown=app:app src/ src/
COPY --chown=app:app app.py model.pkl ./
COPY --chown=app:app reports/metrics.json reports/metrics.json
COPY --chown=app:app data/retail_price.csv data/retail_price.csv

USER app
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
