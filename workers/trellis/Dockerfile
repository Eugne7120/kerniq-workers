FROM pytorch/pytorch:2.4.0-cuda11.8-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SPCONV_ALGO=native \
    ATTN_BACKEND=xformers \
    HF_HOME=/workspace/huggingface \
    PYTHONPATH=/opt/trellis \
    TORCH_CUDA_ARCH_LIST="8.6;8.9"

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential ninja-build libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
ARG TRELLIS_COMMIT=193e0502b5cb3eb5997ec457d5340e95d09b158e
RUN git clone --recurse-submodules --depth 1 https://github.com/microsoft/TRELLIS.git /opt/trellis \
    && git -C /opt/trellis checkout ${TRELLIS_COMMIT}
WORKDIR /opt/trellis
RUN ./setup.sh --basic \
    && pip install --no-cache-dir runpod
RUN pip install --no-cache-dir xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118
RUN pip install --no-cache-dir spconv-cu118
RUN pip install --no-cache-dir https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121/kaolin-0.16.0-cp311-cp311-linux_x86_64.whl
RUN pip install --no-cache-dir transformers==4.46.3 numpy==1.26.4 opencv-python-headless==4.10.0.84 rembg==2.0.57 plyfile==1.1
RUN pip uninstall -y kernels
RUN git clone --depth 1 --branch v0.3.5 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast \
    && pip install --no-cache-dir --no-build-isolation /tmp/nvdiffrast
ARG MIP_SPLATTING_COMMIT=dda02ab5ecf45d6edb8c540d9bb65c7e451345a9
RUN git clone --recurse-submodules --depth 1 https://github.com/autonomousvision/mip-splatting.git /tmp/mip-splatting \
    && git -C /tmp/mip-splatting checkout ${MIP_SPLATTING_COMMIT} \
    && pip install --no-cache-dir --no-build-isolation /tmp/mip-splatting/submodules/diff-gaussian-rasterization

COPY workers/trellis/handler.py /opt/worker/handler.py
WORKDIR /opt/worker
RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN conda install -y -c conda-forge libstdcxx-ng=12
RUN python -c "import trellis; import runpod; import diff_gaussian_rasterization"
CMD ["python", "-u", "handler.py"]
