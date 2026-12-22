# ============================================================
# Stage 1 : Installation des dependances
# ============================================================
FROM python:3.11-slim AS builder

ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /app

COPY requirements-api.txt .

# PyTorch CPU uniquement : pas de dependances CUDA
RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0

# Autres dependances de l'API
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt


# ============================================================
# Stage 2 : Image finale
# ============================================================
FROM python:3.11-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

COPY backend_api/ ./backend_api/
COPY src/ ./src/
COPY configs/ ./configs/
COPY reports/ ./reports/
COPY data/logs/ ./data/logs/

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /app /home/app /opt/venv

ENV HF_HOME=/home/app/.cache/huggingface
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

USER app

EXPOSE 8000

CMD ["uvicorn", "backend_api.main:app", "--host", "0.0.0.0", "--port", "8000"]

