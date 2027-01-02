FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/hf \
    PYTHONPATH=/opt/sippi \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    dssp git curl ca-certificates build-essential && \
    rm -rf /var/lib/apt/lists/* && \
    mkdssp --version

WORKDIR /opt/sippi
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.6.0 torchvision==0.21.0 -r requirements.txt

COPY . .
RUN python -m compileall -q sippi scripts tests && \
    python scripts/get_data.py --verify && \
    pytest -q
