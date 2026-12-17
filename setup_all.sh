#!/usr/bin/env bash
# 一键跑完 1-4 步环境安装 (QE + Python + wrapper + 赝势)
# 用法: bash setup_all.sh [python3.11]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/setup/01_install_qe.sh"
bash "$HERE/setup/02_python_env.sh" "${1:-python3}"
bash "$HERE/setup/03_qe_wrappers.sh"
python3 "$HERE/setup/04_fetch_pseudos.py"
echo
echo "=== 环境就绪。下一步: ==="
echo "  source env.sh"
echo "  # 本地模型: bash serve_vllm.sh <model_dir> [gpu] [port]"
echo "  # 或 API:  export DFT_SOLVER_CONFIG=\$PWD/providers-api.yaml DEEPSEEK_API_KEY=sk-..."
echo "  bash run_task.sh M1_T1_Si_vc_relax"