FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    CARBON_DATA_DIR=/tmp/carbon_data \
    HF_HOME=/tmp/hf_cache \
    XDG_CACHE_HOME=/tmp/.cache \
    PORT=10000

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR $HOME/app

COPY --chown=user:user requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY --chown=user:user . .

RUN mkdir -p /tmp/carbon_data/chroma_db /tmp/carbon_data/workspace /tmp/hf_cache /tmp/.cache \
    && chown -R user:user /tmp/carbon_data /tmp/hf_cache /tmp/.cache $HOME/app

USER user

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
