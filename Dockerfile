FROM python:3.11-slim

# libgomp1 — OpenMP, reikalinga LightGBM ir XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt .
# PyTorch CPU versija (be ~2 GB CUDA bibliotekų), tada likusios bibliotekos
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY . .

# Numatyta: treniravimas su repozitorijoje esančiais nuotraukų požymiais
CMD ["python", "run_all.py", "--skip-images"]
