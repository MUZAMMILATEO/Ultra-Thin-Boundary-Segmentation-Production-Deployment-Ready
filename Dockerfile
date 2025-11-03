# Miniforge already installed; mamba available
FROM condaforge/miniforge3:24.3.0-0

# optional, nicer signal handling (can skip if you want)
RUN apt-get update && apt-get install -y --no-install-recommends tini && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# --- build env first for caching ---
COPY environment.yml /workspace/environment.yml

# MUST match environment.yml:  name: ct-segment
ARG ENV_NAME=ct-segment

RUN mamba env create -f /workspace/environment.yml && conda clean -afy

# Put env on PATH (no 'conda activate' needed)
ENV CONDA_DEFAULT_ENV=${ENV_NAME} \
    PATH=/opt/conda/envs/${ENV_NAME}/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# Optional quick sanity check that key deps import
RUN python -V && python -c "import torch, gradio, cv2, PIL, numpy as np; print('deps ok')"

# --- copy the repo ---
COPY . /workspace

EXPOSE 8080

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "app_doc.py"]