#!/usr/bin/env bash
# Run from a new external directory, with PyTorch already installed.
set -eu
scripts=$(cd "$(dirname "$0")" && pwd)
export TMPDIR="$PWD"
python -m venv --system-site-packages env
source env/bin/activate
python -m pip install --no-cache-dir cmake==4.5.1 transformers==4.57.6 jsonschema==4.26.0 requests
python "$scripts/provision.py"
git init -q llama
git -C llama fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 5090ef2882aa8c665218b633b840ef48afd186c0
git -C llama checkout --detach FETCH_HEAD
cmake -S llama -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=ON -DGGML_CCACHE=OFF
cmake --build build --target llama-server -j 5
