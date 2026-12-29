FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY alembic.ini pyproject.toml ./
COPY alembic ./alembic
COPY src ./src
COPY scripts ./scripts
COPY data ./data
COPY artifacts ./artifacts

RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000

CMD ["sh", "-c", "python scripts/bootstrap.py && uvicorn src.api.main:app --host 0.0.0.0 --port 8000"]
