#!/bin/bash

USE_MEGATRON=${USE_MEGATRON:-1}
USE_SGLANG=${USE_SGLANG:-1}
USE_VLLM=${USE_VLLM:-1}
INSTALL_FLASH_ATTN=${INSTALL_FLASH_ATTN:-0}
PRESERVE_EXISTING_TORCH=${PRESERVE_EXISTING_TORCH:-1}
TARGET_TORCH_VERSION=${TARGET_TORCH_VERSION:-2.4.1}

export MAX_JOBS=32

echo "0. inspect current torch"
python - <<'PY'
try:
    import torch
    print(f"Detected torch: {torch.__version__}")
except Exception:
    print("Detected torch: not installed")
PY

echo "1. install inference frameworks"
if [ "$PRESERVE_EXISTING_TORCH" -eq 1 ]; then
    echo "PRESERVE_EXISTING_TORCH=1, skip auto-install of sglang/vllm/flash-attn because these packages may override torch."
    echo "Current target torch is ${TARGET_TORCH_VERSION}. Install inference frameworks manually after verifying version compatibility."
else
    if [ $USE_SGLANG -eq 1 ]; then
        pip install "sglang[all]==0.5.2" --no-cache-dir && pip install torch-memory-saver --no-cache-dir
    fi
    if [ $USE_VLLM -eq 1 ]; then
        pip install --no-cache-dir "vllm==0.11.0"
    fi
fi

echo "2. install basic packages"
pip install "transformers[hf_xet]>=4.51.0" accelerate datasets peft hf-transfer \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
    ray[default] codetiming hydra-core pylatexenc qwen-vl-utils wandb dill pybind11 liger-kernel mathruler \
    pytest py-spy pre-commit ruff tensorboard 

echo "pyext is lack of maintainace and cannot work with python 3.12."
echo "if you need it for prime code rewarding, please install using patched fork:"
echo "pip install git+https://github.com/ShaohonChen/PyExt.git@py311support"

pip install "nvidia-ml-py>=12.560.30" "fastapi[standard]>=0.115.0" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"


echo "3. install FlashAttention and FlashInfer"
if [ "$PRESERVE_EXISTING_TORCH" -eq 1 ]; then
    echo "Skip flash-attn and flashinfer because prebuilt wheels in this script target a different torch/CUDA stack."
    echo "If you need them, install a wheel that exactly matches your torch, CUDA, Python, and CXX11 ABI."
else
    if [ "$INSTALL_FLASH_ATTN" -eq 1 ]; then
        # Install flash-attn-2.8.1 (cxx11abi=False) for the original torch2.8/cuda12 stack.
        wget -nv https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.1/flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl && \
            pip install --no-cache-dir flash_attn-2.8.1+cu12torch2.8cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
    else
        echo "INSTALL_FLASH_ATTN=0, skip flash-attn wheel install."
    fi

    pip install --no-cache-dir flashinfer-python==0.3.1
fi


if [ $USE_MEGATRON -eq 1 ]; then
    echo "4. install TransformerEngine and Megatron"
    echo "Notice that TransformerEngine installation can take very long time, please be patient"
    pip install "onnxscript==0.3.1"
    NVTE_FRAMEWORK=pytorch pip3 install --no-deps git+https://github.com/NVIDIA/TransformerEngine.git@v2.6
    pip3 install --no-deps git+https://github.com/NVIDIA/Megatron-LM.git@core_v0.13.1
fi


echo "5. May need to fix opencv"
pip install opencv-python
pip install opencv-fixer && \
    python -c "from opencv_fixer import AutoFix; AutoFix()"


if [ $USE_MEGATRON -eq 1 ]; then
    echo "6. Install cudnn python package (avoid being overridden)"
    pip install nvidia-cudnn-cu12==9.10.2.21
fi

echo "Successfully installed all packages"
