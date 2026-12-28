FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    dssp git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    mkdssp --version

ENV TORCH_HOME=/cache/torch \
    HF_HOME=/cache/hf \
    PYTHONPATH=/opt/sippi \
    PYTHONUNBUFFERED=1

WORKDIR /opt/sippi
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 && \
    pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python -m compileall -q sippi scripts tests && \
    python scripts/get_data.py --verify && \
    pytest -q
