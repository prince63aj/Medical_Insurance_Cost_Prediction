FROM python:3.13-slim
WORKDIR /app
COPY requirements-core.txt requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt && useradd --create-home runner
COPY .streamlit/config.toml .streamlit/config.toml
COPY dashboard.css monitoring.py app.py train_model.py explain.py report.py insurance.csv benchmark.csv ./
RUN python train_model.py
USER runner
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
