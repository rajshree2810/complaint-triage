# Streamlit UI (default). Works on Hugging Face Spaces (Docker SDK, port 7860) and locally.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY app ./app
COPY models ./models
COPY reports ./reports
COPY tests/fixtures ./tests/fixtures

# Hugging Face Spaces runs the container as user 1000; the app writes prediction logs under /app/logs
RUN useradd -m -u 1000 appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')"

# To run the REST API instead of the UI:  docker run -p 8000:8000 IMAGE uvicorn src.triage.api:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
