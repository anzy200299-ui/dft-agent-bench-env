#!/usr/bin/env bash
# 启动本地 vLLM OpenAI 兼容服务, 供 solver 调用 (本地模型路线, 需要 1 张 ≥40GB 显存的 GPU)
# 用法: bash serve_vllm.sh <model_dir> [gpu_id] [port]
# 例:   bash serve_vllm.sh /data/models/Qwen3.5-9B 0 8000
set -euo pipefail
MODEL_DIR="${1:?usage: serve_vllm.sh <model_dir> [gpu_id] [port]}"
GPU="${2:-0}"
PORT="${3:-8000}"
# GPU 被其他任务占用时调低 (vLLM 按整卡总显存的比例申请, 空闲不足会拒绝启动)
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="${DFT_RUNTIME_DIR:-$REPO_ROOT/.runtime}"
LOG_DIR="$RUNTIME/logs"
mkdir -p "$LOG_DIR"

VLLM_BIN="${VLLM_BIN:-$(command -v vllm || true)}"
[[ -n "$VLLM_BIN" ]] || { echo "ERROR: 找不到 vllm, 先 pip install vllm (见 README §本地模型)"; exit 1; }

export CUDA_VISIBLE_DEVICES="$GPU"
export VLLM_USE_MODELSCOPE=False

# --- flashinfer JIT 的 CUDA 头文件问题 (实测踩坑, CUDA ≥13 的机器可整段删掉) ---
# vllm 的 GDN prefill kernel 首次运行要 JIT 编译, 需要 CUDA 13 的 nvcc;
# 系统 /usr/local/cuda 常是 12.x。pip 装的 nvidia-cuda-nvcc-cu13 自带 13.x nvcc,
# 但 CCCL 会强校验 CTK 版本 (pip cu13 头 13.0 vs nvcc 13.5 报错),
# 用 -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK 关掉强校验, 并 prepend crt 头。
# 不想折腾 JIT 也可以加 --gdn-prefill-backend triton 直接跳过。
VLLM_ENV="$(dirname "$(dirname "$VLLM_BIN")")"
CU13="$(echo "$VLLM_ENV"/lib/python3.*/site-packages/nvidia/cu13)"
if [[ -d "$CU13/bin" ]]; then
  export CUDA_HOME="$CU13"
  export PATH="$CU13/bin:$PATH"
  # vllm 的 C 扩展链接 libcudart.so.13, 必须让动态链接器找到 cu13 运行库
  export LD_LIBRARY_PATH="$CU13/lib:${LD_LIBRARY_PATH:-}"
  export NVCC_PREPEND_FLAGS="-I$CU13/include/crt -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
  export VLLM_USE_FLASHINFER_SAMPLER=0
  echo "[serve] 使用 pip cu13 nvcc: $CU13"
fi

echo "[serve] model=$MODEL_DIR gpu=$GPU port=$PORT log=$LOG_DIR/vllm-$PORT.log"
exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name qwen3.5-9b \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len 131072 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  >> "$LOG_DIR/vllm-$PORT.log" 2>&1