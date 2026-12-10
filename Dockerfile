FROM python:3.10-slim

WORKDIR /app

# CPU-only torch keeps the image small; the demo does not need a GPU.
# The base image's pip (23.0) rejects wheels on the CPU index whose metadata spells the name
# differently (typing_extensions), then fails building the sdist; a current pip accepts them.
COPY requirements.txt .
RUN pip install --no-cache-dir pip==26.3 \
    && pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Code and configs only (.dockerignore). Checkpoints are mounted at /app/checkpoints at run time:
# they are git-ignored and ~256 MB per DistilBERT model, so they are not baked into the image.
COPY . .

# Non-root user; its home holds the TextAttack / TF-Hub / NLTK downloads made by the first
# TextFooler attack (~1 GB, a few minutes; README shows how to keep them in a volume).
RUN useradd --create-home app && chown -R app /app
USER app
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
