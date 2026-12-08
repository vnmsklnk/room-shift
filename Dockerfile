FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates git jq libglib2.0-0 python3.10-dev python3.10-venv \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python3.10 -m venv .venv \
    && .venv/bin/python -m pip install --upgrade pip \
    && .venv/bin/python -m pip install --no-cache-dir -r requirements.txt
COPY scene_changes/ scene_changes/
COPY run_pipeline.sh .
COPY config.yaml .
ENV SCD_DATASETS_DIR=/datasets
COPY eval/ eval/
ENTRYPOINT ["./run_pipeline.sh"]
