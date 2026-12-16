FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install lean runtime dependencies only (skips Jupyter/Matplotlib/Seaborn)
RUN pip install --upgrade pip \
    && pip install \
        "streamlit>=1.57,<2.0" \
        "pandas>=2.2.0" \
        "numpy>=1.26.0" \
        "scipy>=1.12.0" \
        "statsmodels>=0.14.0" \
        "plotly>=5.20.0"

# Copy application code, config, static assets, and cleaned data
COPY .streamlit/ ./.streamlit/
COPY static/ ./static/
COPY data/cleaned/ ./data/cleaned/
COPY src/ ./src/
COPY mockup.py clean_data.py read_pb.py ./

# Run as a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "mockup.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
