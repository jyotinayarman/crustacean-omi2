# Amodelsubmit: Qwen edit + BiRefNet + Hunyuan3D shape + paint
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive

LABEL name="404asubmit" maintainer="404gen"

# Install docker dependencies
# Installing python 3.11, enbaling channel
RUN apt update -y &&  \
    apt-get install software-properties-common -y &&  \
    apt update -y &&  \
    add-apt-repository ppa:deadsnakes/ppa -y &&  \
    apt update -y  &&\
    apt install -y wget gnupg

# Add NVIDIA repo for CUDA 12.8
RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    rm cuda-keyring_1.1-1_all.deb

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    git \
    cmake \
    lld \
    zstd \
    ninja-build \
    python3.11 \
    python3-pip \
    python3-wheel \
    python3-pybind11 \
    pybind11-dev \
    libjpeg-dev  \
    zlib1g-dev \
    cuda-toolkit-12-8 \
    cuda-nvcc-12-8 \
    cuda-libraries-dev-12-8 \
    cuda-nvtx-12-8 \
    && rm -rf /var/lib/apt/lists/*

# rebinding names for python, pip, gcc, g++
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 120 &&  \
    update-alternatives --install /usr/bin/python python /usr/bin/python3 120

# Set environment variables
ENV LD_LIBRARY_PATH=/usr/lib64:$LD_LIBRARY_PATH

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV TORCH_CUDA_ARCH_LIST="8.9;9.0;10.0;12.0"

# Unbuffered Python so logs show immediately in serverless/cloud
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Model cache: set HY3DGEN_MODELS when running (e.g. -e HY3DGEN_MODELS=/app/cache or mount volume).
# To convert .ckpt to .safetensors (needs ~16GB RAM), run with same env:
#   docker run ... -e HY3DGEN_MODELS=/app/cache -v /path/to/cache:/app/cache python convert_ckpt_to_safetensors.py
ENV HY3DGEN_MODELS=/app/cache

# Copy requirements first for better caching
COPY requirements.txt /app/
RUN wget -q https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl && \
    pip install flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl && \
    rm flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
RUN pip install -r requirements.txt

# Copy application source
COPY . /app

# Download RealESRGAN checkpoint if not present (required for paint pipeline)
COPY docker/download_realesrgan.py /tmp/download_realesrgan.py
RUN mkdir -p /app/modules/hunyuan/paint/ckpt && \
    python3 /tmp/download_realesrgan.py && \
    rm /tmp/download_realesrgan.py

 # # Pre-download shape model so runtime does not need network (tencent/Hunyuan3D-2.1)
# RUN mkdir -p /app/cache && HY3DGEN_MODELS=/app/cache python3 /app/docker/ensure_shape_model.py

# Compile C++/CUDA extensions for Hunyuan paint pipeline
# Note: These must be compiled after requirements.txt is installed (torch needed for CUDA extension build)

# 1. Compile mesh_inpaint_processor (pybind11 C++ extension) - fail build if it fails so logs show
WORKDIR /app/modules/hunyuan/paint/DifferentiableRenderer
RUN set -eux && \
    echo "=== Compiling mesh_inpaint_processor ===" && \
    INCLUDES=$(python3 -m pybind11 --includes) && \
    SUFFIX=$(python3-config --extension-suffix) && \
    echo "Python includes: $INCLUDES" && \
    echo "Extension suffix: $SUFFIX" && \
    echo "Source file exists: $(test -f mesh_inpaint_processor.cpp && echo 'YES' || echo 'NO')" && \
    c++ -O3 -Wall -shared -std=c++11 -fPIC $INCLUDES mesh_inpaint_processor.cpp -o mesh_inpaint_processor$SUFFIX 2>&1 && \
    echo "=== Compilation successful ===" && \
    ls -lh mesh_inpaint_processor*.so && \
    echo "=== Verification complete ===" || \
    (echo "=== ERROR: mesh_inpaint_processor compilation FAILED ===" && exit 1)

# 2. Compile custom_rasterizer (CUDA extension) - REQUIRED for paint pipeline
WORKDIR /app/modules/hunyuan/paint/custom_rasterizer
RUN pip install --no-build-isolation -e . || (echo "ERROR: custom_rasterizer compilation failed - this is required for paint pipeline!" && exit 1)

WORKDIR /app

COPY docker/entrypoint.sh /app/entrypoint.sh
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

EXPOSE 10006

ENTRYPOINT ["/app/entrypoint.sh"]
CMD []
