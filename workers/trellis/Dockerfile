FROM pytorch/pytorch:2.4.0-cuda11.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SPCONV_ALGO=native \
    ATTN_BACKEND=xformers \
    HF_HOME=/workspace/huggingface \
    PYTHONPATH=/opt/trellis

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential ninja-build libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ARG TRELLIS_COMMIT=193e0502b5cb3eb5997ec457d5340e95d09b158e
RUN git clone --recurse-submodules --depth 1 https://github.com/microsoft/TRELLIS.git /opt/trellis \
    && git -C /opt/trellis checkout ${TRELLIS_COMMIT}
WORKDIR /opt/trellis
RUN ./setup.sh --basic --xformers --spconv --kaolin --nvdiffrast \
    && pip install --no-cache-dir runpod

COPY workers/trellis/handler.py /opt/worker/handler.py
WORKDIR /opt/worker
RUN python -c "import trellis; import runpod"
CMD ["python", "-u", "handler.py"]
