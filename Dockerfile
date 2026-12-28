
# Stage 1: Builder
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install uv==0.1.10

RUN uv venv /app/.venv

COPY requirements.txt .

# Install setuptools for pkg_resources compatibility with MLflow
RUN uv pip install setuptools==69.5.1
RUN uv pip install sqlalchemy==2.0.27
RUN uv pip install -r requirements.txt


# Stage 2: Runtime
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN useradd -m appuser

COPY --from=builder /app/.venv /app/.venv

COPY src/ /app/src/

RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app

USER appuser

CMD ["python", "src/train.py"]
