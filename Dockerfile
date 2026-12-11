FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

# PyTorch CPU versija (be ~2 GB CUDA bibliotekų) — atskiras sluoksnis, kad keičiant
# requirements.txt nereikėtų iš naujo siųstis torch
ARG TORCH_VERSION=2.15.0
RUN pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Numatyta: neuroninio tinklo mokymas su repozitorijoje esančiais nuotraukų požymiais
CMD ["python", "run_all.py", "--skip-images"]
